"""Training script for BEVFormer Map Predictor"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import argparse
from pathlib import Path
from tqdm import tqdm
import json
import os

from models.bevformer_map_model import build_bevformer_map_predictor
from data.dataset import BEVMapDataset, collate_fn
from data.transforms import BEVMapTransforms
from losses.map_loss import MapReconstructionLoss
from utils.metrics import compute_chamfer_distance, compute_semantic_accuracy


class Trainer:
    """Trainer for BEVFormer Map Predictor"""
    
    def __init__(self, args):
        self.args = args
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Create output directory
        self.output_dir = Path(args.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize tensorboard
        self.writer = SummaryWriter(log_dir=str(self.output_dir / 'logs'))
        
        # Build model
        print("Building model...")
        self.model = build_bevformer_map_predictor({
            'backbone': args.backbone,
            'pretrained_backbone': args.pretrained,
            'bev_h': args.bev_h,
            'bev_w': args.bev_w,
            'bev_range': (-args.bev_range, args.bev_range),
            'embed_dim': args.embed_dim,
            'num_map_queries': args.num_queries,
            'decoder_num_layers': args.decoder_layers,
            'num_cameras': args.num_cameras,
        })
        self.model = self.model.to(self.device)
        self.model.print_model_summary()
        
        # Loss function
        self.criterion = MapReconstructionLoss(
            weight_geom=args.weight_geom,
            weight_subtype=args.weight_subtype,
            weight_turn=args.weight_turn,
            weight_speed=args.weight_speed,
            weight_conf=args.weight_conf,
            conf_pos_weight=args.conf_pos_weight,
            matcher_cost_conf=args.matcher_cost_conf,
        )
        
        # Optimizer with separate learning rates for backbone and decoder
        # Backbone uses lower LR (0.01x by default) to prevent weight drift from pretrained
        backbone_params = []
        decoder_params = []
        for name, param in self.model.named_parameters():
            if 'image_backbone' in name:
                backbone_params.append(param)
            else:
                decoder_params.append(param)
        
        print(f"Backbone params: {len(backbone_params)}, Decoder params: {len(decoder_params)}")
        print(f"Backbone LR: {args.lr * args.backbone_lr_ratio:.2e}, Decoder LR: {args.lr:.2e}")
        
        self.optimizer = torch.optim.AdamW([
            {'params': backbone_params, 'lr': args.lr * args.backbone_lr_ratio, 'name': 'backbone'},
            {'params': decoder_params, 'lr': args.lr, 'name': 'decoder'},
        ], weight_decay=args.weight_decay)
        
        # Learning rate scheduler
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=args.epochs,
            eta_min=args.lr_min,
        )
        
        # Datasets
        print("Loading datasets...")
        # For overfit testing: disable all augmentations in training
        train_transform = BEVMapTransforms(
            training=False,  # Disable augmentations
            image_size=(args.image_h, args.image_w),  # Fixed: (H, W) order
        )
        
        val_transform = BEVMapTransforms(
            training=False,
            image_size=(args.image_h, args.image_w),  # Fixed: (H, W) order
        )
        
        self.train_dataset = BEVMapDataset(
            data_path=args.train_data,
            transform=train_transform,
            max_map_elements=args.num_queries,
            training=True,
        )
        
        self.val_dataset = BEVMapDataset(
            data_path=args.val_data,
            transform=val_transform,
            max_map_elements=args.num_queries,
            training=False,
        )
        
        # Dataloaders
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            collate_fn=collate_fn,
            pin_memory=True,
        )
        
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=collate_fn,
            pin_memory=True,
        )
        
        print(f"Train dataset: {len(self.train_dataset)} samples")
        print(f"Val dataset: {len(self.val_dataset)} samples")
        
        # Training state
        self.start_epoch = 0
        self.best_val_loss = float('inf')
        self.global_step = 0
        
        # Resume from checkpoint if specified
        if args.resume:
            self.load_checkpoint(args.resume)
    
    def train_epoch(self, epoch):
        """Train for one epoch"""
        self.model.train()
        
        total_loss = 0.0
        loss_components = {'geom': 0.0, 'subtype': 0.0, 'turn': 0.0, 'speed': 0.0, 'conf': 0.0}
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}/{self.args.epochs}', dynamic_ncols=True)
        for batch_idx, batch in enumerate(pbar):
            # Move to device
            images = batch['images'].to(self.device)
            camera_intrinsics = batch['camera_intrinsics'].to(self.device)
            camera_extrinsics = batch['camera_extrinsics'].to(self.device)
            map_elements = {k: v.to(self.device) for k, v in batch['map_elements'].items()}
            
            # Forward pass
            predictions = self.model(images, camera_intrinsics, camera_extrinsics)
            
            # Compute loss
            losses = self.criterion(predictions, map_elements)
            loss = losses['loss']
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Compute gradient norm before clipping (for monitoring)
            total_norm = 0.0
            for p in self.model.parameters():
                if p.grad is not None:
                    total_norm += p.grad.data.norm(2).item() ** 2
            grad_norm = total_norm ** 0.5
            
            # Gradient clipping
            if self.args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.grad_clip)
            
            self.optimizer.step()
            
            # Update metrics
            total_loss += loss.item()
            for key in ['geom', 'subtype', 'turn', 'speed', 'conf']:
                loss_components[key] += losses[f'loss_{key}'].item()
            
            # Log to tensorboard
            if self.global_step % self.args.log_interval == 0:
                self.writer.add_scalar('train/loss', loss.item(), self.global_step)
                for key, value in losses.items():
                    if key != 'loss':
                        self.writer.add_scalar(f'train/{key}', value.item(), self.global_step)
                
                # Log learning rates (backbone and decoder) and gradient norm
                self.writer.add_scalar('train/lr_backbone', self.optimizer.param_groups[0]['lr'], self.global_step)
                self.writer.add_scalar('train/lr_decoder', self.optimizer.param_groups[1]['lr'], self.global_step)
                self.writer.add_scalar('train/grad_norm', grad_norm, self.global_step)
            
            self.global_step += 1
            
            # Update progress bar with detailed loss breakdown
            pbar.set_postfix({
                'L': f'{loss.item():.2f}',
                'geo': f'{losses["loss_geom"].item():.2f}',
                'sub': f'{losses["loss_subtype"].item():.2f}',
                'turn': f'{losses["loss_turn"].item():.2f}',
                'gn': f'{grad_norm:.1f}',  # gradient norm (should be <1 if clipping works)
            })
        
        # Compute epoch averages
        num_batches = len(self.train_loader)
        avg_loss = total_loss / num_batches
        avg_components = {k: v / num_batches for k, v in loss_components.items()}
        
        return avg_loss, avg_components
    
    @torch.no_grad()
    def validate(self, epoch):
        """Validate model"""
        self.model.eval()
        
        total_loss = 0.0
        total_chamfer = 0.0
        total_subtype_acc = 0.0
        total_turn_acc = 0.0
        
        pbar = tqdm(self.val_loader, desc='Validating')
        for batch in pbar:
            # Move to device
            images = batch['images'].to(self.device)
            camera_intrinsics = batch['camera_intrinsics'].to(self.device)
            camera_extrinsics = batch['camera_extrinsics'].to(self.device)
            map_elements = {k: v.to(self.device) for k, v in batch['map_elements'].items()}
            
            # Forward pass
            predictions = self.model(images, camera_intrinsics, camera_extrinsics)
            
            # Compute loss
            losses = self.criterion(predictions, map_elements)
            total_loss += losses['loss'].item()
            
            # Compute metrics
            chamfer = compute_chamfer_distance(
                predictions['boundary_points'],
                map_elements['boundary_points']
            )
            total_chamfer += chamfer.mean().item()
            
            semantic_acc = compute_semantic_accuracy(
                predictions['subtypes_logits'],
                map_elements['subtypes'],
                predictions['turn_directions_logits'],
                map_elements['turn_directions'],
                map_elements['element_mask'],
            )
            total_subtype_acc += semantic_acc['subtype_acc']
            total_turn_acc += semantic_acc['turn_acc']
        
        # Compute averages
        num_batches = len(self.val_loader)
        avg_loss = total_loss / num_batches
        avg_chamfer = total_chamfer / num_batches
        avg_subtype_acc = total_subtype_acc / num_batches
        avg_turn_acc = total_turn_acc / num_batches
        
        # Log to tensorboard
        self.writer.add_scalar('val/loss', avg_loss, epoch)
        self.writer.add_scalar('val/chamfer_distance', avg_chamfer, epoch)
        self.writer.add_scalar('val/subtype_acc', avg_subtype_acc, epoch)
        self.writer.add_scalar('val/turn_acc', avg_turn_acc, epoch)
        
        return avg_loss, avg_chamfer, avg_subtype_acc, avg_turn_acc
    
    def save_checkpoint(self, epoch, is_best=False):
        """Save checkpoint"""
        # Save model configuration
        model_config = {
            'backbone': self.args.backbone,
            'pretrained_backbone': self.args.pretrained,
            'bev_h': self.args.bev_h,
            'bev_w': self.args.bev_w,
            'bev_range': (-self.args.bev_range, self.args.bev_range),
            'embed_dim': self.args.embed_dim,
            'num_map_queries': self.args.num_queries,
            'decoder_num_layers': self.args.decoder_layers,
            'num_cameras': self.args.num_cameras,
        }
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'global_step': self.global_step,
            'model_config': model_config,  # Save model configuration
            'args': vars(self.args),  # Save all training arguments
        }
        
        # Save latest checkpoint
        latest_path = self.output_dir / 'latest_checkpoint.pth'
        torch.save(checkpoint, latest_path)
        
        # Save best checkpoint
        if is_best:
            best_path = self.output_dir / 'best_checkpoint.pth'
            torch.save(checkpoint, best_path)
            print(f"Saved best checkpoint to {best_path}")
        
        # Save periodic checkpoint
        if epoch % self.args.save_interval == 0:
            epoch_path = self.output_dir / f'checkpoint_epoch_{epoch}.pth'
            torch.save(checkpoint, epoch_path)
    
    def load_checkpoint(self, checkpoint_path):
        """Load checkpoint"""
        print(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # Check if checkpoint contains deprecated spatial_cross_attention weights
        state_dict = checkpoint['model_state_dict']
        sca_keys = [k for k in state_dict.keys() if 'spatial_cross_attention' in k]
        
        if sca_keys:
            print(f"\nNote: Checkpoint contains {len(sca_keys)} deprecated 'spatial_cross_attention' weights.")
            print("These will be ignored. The model was trained with DirectCrossAttentionDecoder.")
            # Filter out deprecated keys
            state_dict = {k: v for k, v in state_dict.items() if 'spatial_cross_attention' not in k}
        
        # Load state dict (strict=False to handle any minor mismatches)
        missing_keys, unexpected_keys = self.model.load_state_dict(state_dict, strict=False)
        if missing_keys:
            print(f"Warning: Missing keys in checkpoint: {missing_keys}")
        if unexpected_keys:
            print(f"Warning: Unexpected keys in checkpoint: {unexpected_keys}")
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.start_epoch = checkpoint['epoch'] + 1
        self.best_val_loss = checkpoint['best_val_loss']
        self.global_step = checkpoint['global_step']
        
        print(f"Resumed from epoch {self.start_epoch}")
    
    def train(self):
        """Main training loop"""
        print("Starting training...")
        
        for epoch in range(self.start_epoch, self.args.epochs):
            # Train
            train_loss, train_components = self.train_epoch(epoch)
            
            # Validate
            val_loss, val_chamfer, val_subtype_acc, val_turn_acc = self.validate(epoch)
            
            # Learning rate scheduling
            self.scheduler.step()
            
            # Print epoch summary
            print(f"\nEpoch {epoch}/{self.args.epochs}")
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss:   {val_loss:.4f}")
            print(f"  Val Chamfer: {val_chamfer:.3f} m")
            print(f"  Val Subtype Acc: {val_subtype_acc:.3f}")
            print(f"  Val Turn Acc: {val_turn_acc:.3f}")
            
            # Save checkpoint
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
            
            self.save_checkpoint(epoch, is_best)
        
        print("Training complete!")
        self.writer.close()


def main():
    parser = argparse.ArgumentParser(description='Train BEVFormer Map Predictor')
    
    # Data
    parser.add_argument('--train_data', type=str, required=True,
                        help='Path to training data JSON')
    parser.add_argument('--val_data', type=str, required=True,
                        help='Path to validation data JSON')
    
    # Model
    parser.add_argument('--backbone', type=str, default='resnet50',
                        choices=['resnet18', 'resnet34', 'resnet50', 'resnet101'])
    parser.add_argument('--pretrained', action='store_true', default=True,
                        help='Use pretrained backbone')
    parser.add_argument('--bev_h', type=int, default=200,
                        help='BEV grid height')
    parser.add_argument('--bev_w', type=int, default=200,
                        help='BEV grid width')
    parser.add_argument('--bev_range', type=float, default=50.0,
                        help='BEV range in meters')
    parser.add_argument('--embed_dim', type=int, default=256,
                        help='Embedding dimension')
    parser.add_argument('--num_cameras', type=int, default=11,
                        help='Number of cameras in multi-camera setup')
    parser.add_argument('--num_queries', type=int, default=100,
                        help='Number of map element queries')
    parser.add_argument('--decoder_layers', type=int, default=6,
                        help='Number of decoder layers')
    
    # Training
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=4,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=2e-4,
                        help='Learning rate')
    parser.add_argument('--lr_min', type=float, default=1e-6,
                        help='Minimum learning rate')
    parser.add_argument('--backbone_lr_ratio', type=float, default=0.001,
                        help='Backbone LR multiplier (default: 0.01x decoder LR)')
    parser.add_argument('--weight_decay', type=float, default=1e-6,
                        help='Weight decay')
    parser.add_argument('--grad_clip', type=float, default=1.0,
                        help='Gradient clipping max norm')
    
    # Loss weights
    parser.add_argument('--weight_geom', type=float, default=5.0,
                        help='Weight for geometry loss')
    parser.add_argument('--weight_subtype', type=float, default=2.0,
                        help='Weight for subtype loss')
    parser.add_argument('--weight_turn', type=float, default=1.0,
                        help='Weight for turn direction loss')
    parser.add_argument('--weight_speed', type=float, default=1.0,
                        help='Weight for speed limit loss')
    parser.add_argument('--weight_conf', type=float, default=1.0,
                        help='Weight for confidence/objectness loss')
    parser.add_argument('--conf_pos_weight', type=float, default=5.0,
                        help='Positive weight for confidence BCE (addresses class imbalance)')
    parser.add_argument('--matcher_cost_conf', type=float, default=0.0,
                        help='Matching cost weight for confidence (default 0 - disabled to avoid circular dependency)')
    
    # Data augmentation
    parser.add_argument('--image_h', type=int, default=360,
                        help='Image height after resize')
    parser.add_argument('--image_w', type=int, default=640,
                        help='Image width after resize')
    
    # System
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    parser.add_argument('--output_dir', type=str, default='outputs',
                        help='Output directory')
    parser.add_argument('--log_interval', type=int, default=10,
                        help='Logging interval (steps)')
    parser.add_argument('--save_interval', type=int, default=10,
                        help='Checkpoint save interval (epochs)')
    parser.add_argument('--resume', type=str, default=None,
                        help='Resume from checkpoint')
    
    args = parser.parse_args()
    
    # Save args
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / 'args.json', 'w') as f:
        json.dump(vars(args), f, indent=2)
    
    # Train
    trainer = Trainer(args)
    trainer.train()


if __name__ == '__main__':
    main()

