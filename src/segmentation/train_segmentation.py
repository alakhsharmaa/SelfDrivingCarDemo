import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
from torchvision.utils import save_image
from torch.utils.data import Dataset, DataLoader, random_split
from PIL import Image
import glob

# ----------- Simulate Training Data ------------
def simulate_scene():
    """
    STUB: Return a random (img, mask) pair for demo purposes only.
    Replace with the actual call to your 3-lane pygame env: should return
    - img: HxWx3 numpy uint8 (sim road/cars RGB)
    - mask: HxWx1 or HxWx3 uint8 (segmentation, e.g. 0=bg,1=road,2=lane,3=car)
    """
    H, W = 400, 900  # Match your demo dimensions
    img = np.zeros((H,W,3), dtype=np.uint8)
    mask = np.zeros((H,W), dtype=np.uint8)
    
    # Road configuration (matching your demo)
    ROAD_WIDTH = 300
    LANE_WIDTH = ROAD_WIDTH // 3
    road_x_start = W // 4
    road_x_end = road_x_start + ROAD_WIDTH
    
    # Background (dark gray)
    img[:, :, :] = 30
    mask[:, :] = 0  # background
    
    # Road (black)
    img[:, road_x_start:road_x_end, :] = 0
    mask[:, road_x_start:road_x_end] = 1  # road class
    
    # Road boundaries (white solid lines on left and right edges)
    boundary_width = 4
    img[:, road_x_start:road_x_start+boundary_width, :] = 255
    img[:, road_x_end-boundary_width:road_x_end, :] = 255
    mask[:, road_x_start:road_x_start+boundary_width] = 2  # boundary
    mask[:, road_x_end-boundary_width:road_x_end] = 2  # boundary
    
    # Lane dividers (white dotted lines - 2 dividers for 3 lanes)
    # Match demo: width 2 pixels (demo uses pygame.draw.line with width 2)
    lane1_x = road_x_start + LANE_WIDTH
    lane2_x = road_x_start + 2 * LANE_WIDTH
    # Dotted pattern: draw every 16 pixels with 16 pixel gaps (matches demo)
    for y in range(0, H, 32):
        y_end = min(y + 16, H)
        # Width 2 pixels to match demo (was 4)
        img[y:y_end, lane1_x-1:lane1_x+1, :] = 255  # First lane divider (2px wide)
        img[y:y_end, lane2_x-1:lane2_x+1, :] = 255  # Second lane divider (2px wide)
        mask[y:y_end, lane1_x-1:lane1_x+1] = 2  # lane marking
        mask[y:y_end, lane2_x-1:lane2_x+1] = 2  # lane marking
    
    # Random cars (red) in random lanes - match demo car appearance
    # Demo cars have: main body (red) + roof (light blue) + rounded corners
    num_cars = np.random.randint(1, 5)
    for _ in range(num_cars):
        lane = np.random.randint(0, 3)
        car_x = road_x_start + lane * LANE_WIDTH + LANE_WIDTH // 2
        car_y = np.random.randint(50, H - 100)
        car_w, car_h = 30, 50
        y1, y2 = max(0, car_y - car_h//2), min(H, car_y + car_h//2)
        x1, x2 = max(road_x_start, car_x - car_w//2), min(road_x_end, car_x + car_w//2)
        
        # Draw car body (red) - matches demo RED = (220,55,55)
        img[y1:y2, x1:x2, 0] = 220  # Red car body
        img[y1:y2, x1:x2, 1] = 55
        img[y1:y2, x1:x2, 2] = 55
        
        # Draw car roof (light blue) - matches demo roof color (220,220,255)
        # Roof is smaller: 6px margin on sides, 10px from top, 22px from bottom
        roof_y1 = y1 + 10
        roof_y2 = y2 - 22
        roof_x1 = x1 + 6
        roof_x2 = x2 - 6
        if roof_y2 > roof_y1 and roof_x2 > roof_x1:
            img[roof_y1:roof_y2, roof_x1:roof_x2, 0] = 220  # Light blue roof
            img[roof_y1:roof_y2, roof_x1:roof_x2, 1] = 220
            img[roof_y1:roof_y2, roof_x1:roof_x2, 2] = 255
        
        # Mark entire car area as car class (including roof)
        mask[y1:y2, x1:x2] = 3  # car class
    
    # Add agent car (blue) at bottom - matches demo BLUE = (60,180,255)
    # Agent car is always present in demo, so include it in training
    agent_lane = np.random.randint(0, 3)  # Random lane for agent
    agent_car_x = road_x_start + agent_lane * LANE_WIDTH + LANE_WIDTH // 2
    agent_car_y = H - 70  # Bottom of screen, matches demo
    agent_car_w, agent_car_h = 30, 50
    agent_y1 = max(0, agent_car_y - agent_car_h//2)
    agent_y2 = min(H, agent_car_y + agent_car_h//2)
    agent_x1 = max(road_x_start, agent_car_x - agent_car_w//2)
    agent_x2 = min(road_x_end, agent_car_x + agent_car_w//2)
    
    # Draw agent car body (blue) - matches demo BLUE = (60,180,255)
    img[agent_y1:agent_y2, agent_x1:agent_x2, 0] = 60   # Blue car body
    img[agent_y1:agent_y2, agent_x1:agent_x2, 1] = 180
    img[agent_y1:agent_y2, agent_x1:agent_x2, 2] = 255
    
    # Draw agent car roof (light blue)
    agent_roof_y1 = agent_y1 + 10
    agent_roof_y2 = agent_y2 - 22
    agent_roof_x1 = agent_x1 + 6
    agent_roof_x2 = agent_x2 - 6
    if agent_roof_y2 > agent_roof_y1 and agent_roof_x2 > agent_roof_x1:
        img[agent_roof_y1:agent_roof_y2, agent_roof_x1:agent_roof_x2, 0] = 220  # Light blue roof
        img[agent_roof_y1:agent_roof_y2, agent_roof_x1:agent_roof_x2, 1] = 220
        img[agent_roof_y1:agent_roof_y2, agent_roof_x1:agent_roof_x2, 2] = 255
    
    # Mark agent car as car class
    mask[agent_y1:agent_y2, agent_x1:agent_x2] = 3  # car class
    
    return img.transpose(2,0,1), mask[np.newaxis, ...]  # as torch expects

def generate_data(num_samples=300, save_dir='data/seg_train'):
    os.makedirs(save_dir, exist_ok=True)
    for i in range(num_samples):
        img, mask = simulate_scene()
        save_image(torch.tensor(img).float()/255., f'{save_dir}/img_{i:03d}.png')
        save_image(torch.tensor(mask).float()/3., f'{save_dir}/mask_{i:03d}.png')
    print(f"Saved {num_samples} samples to {save_dir}")

# ----------- Dataset Class ------------
class SegmentationDataset(Dataset):
    def __init__(self, data_dir='data/seg_train', transform=None):
        self.data_dir = data_dir
        self.img_files = sorted(glob.glob(os.path.join(data_dir, 'img_*.png')))
        self.mask_files = sorted(glob.glob(os.path.join(data_dir, 'mask_*.png')))
        assert len(self.img_files) == len(self.mask_files), "Mismatch in image/mask count"
        self.transform = transform
        
    def __len__(self):
        return len(self.img_files)
    
    def __getitem__(self, idx):
        # Load image (3 channels, normalized to [0,1])
        img = Image.open(self.img_files[idx]).convert('RGB')
        img = np.array(img).transpose(2, 0, 1).astype(np.float32) / 255.0
        
        # Load mask (single channel, values 0-3)
        mask = Image.open(self.mask_files[idx]).convert('L')
        mask = np.array(mask).astype(np.int64)
        # Convert from [0-255] range back to [0-3] class labels
        mask = (mask * 3 / 255).astype(np.int64)
        mask = np.clip(mask, 0, 3)
        
        return torch.tensor(img), torch.tensor(mask)

# ----------- Simple Segmentation Model (mini U-Net) ------------
class SimpleUNet(nn.Module):
    def __init__(self, in_ch=3, out_ch=4):  # 4 classes: bg, road, lane/boundary, car
        super().__init__()
        self.enc1 = nn.Sequential(nn.Conv2d(in_ch,16,3,1,1), nn.ReLU(), nn.Conv2d(16,16,3,1,1), nn.ReLU())
        self.enc2 = nn.Sequential(nn.Conv2d(16,32,3,2,1), nn.ReLU(), nn.Conv2d(32,32,3,1,1), nn.ReLU())
        self.dec1 = nn.Sequential(nn.ConvTranspose2d(32,16,2,2), nn.ReLU())
        self.outconv = nn.Conv2d(32, out_ch, 1)
    def forward(self, x):
        x1 = self.enc1(x)
        x2 = self.enc2(x1)
        xd = self.dec1(x2)
        xc = torch.cat([x1, xd], 1)
        out = self.outconv(xc)
        return out

# ----------- Evaluation Functions ------------
def calculate_iou(pred, target, num_classes=4):
    """Calculate Intersection over Union (IoU) for each class"""
    ious = []
    pred = pred.cpu().numpy()
    target = target.cpu().numpy()
    
    for cls in range(num_classes):
        pred_cls = (pred == cls)
        target_cls = (target == cls)
        intersection = np.logical_and(pred_cls, target_cls).sum()
        union = np.logical_or(pred_cls, target_cls).sum()
        
        if union == 0:
            iou = 1.0 if intersection == 0 else 0.0
        else:
            iou = intersection / union
        ious.append(iou)
    
    return np.array(ious)

def evaluate(model, dataloader, device, num_classes=4):
    """Evaluate model on validation set"""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_pixels = 0
    class_ious = np.zeros(num_classes)
    num_batches = 0
    num_samples = 0
    
    loss_fn = nn.CrossEntropyLoss()
    
    with torch.no_grad():
        for images, masks in dataloader:
            images = images.to(device)
            masks = masks.to(device)
            
            batch_size = images.size(0)
            outputs = model(images)
            loss = loss_fn(outputs, masks)
            
            total_loss += loss.item()
            num_batches += 1
            
            # Calculate accuracy
            pred = torch.argmax(outputs, dim=1)
            total_correct += (pred == masks).sum().item()
            total_pixels += masks.numel()
            
            # Calculate IoU for each class
            for i in range(batch_size):
                ious = calculate_iou(pred[i], masks[i], num_classes)
                class_ious += ious
                num_samples += 1
    
    model.train()
    
    avg_loss = total_loss / num_batches if num_batches > 0 else 0
    accuracy = total_correct / total_pixels if total_pixels > 0 else 0
    class_ious_avg = class_ious / num_samples if num_samples > 0 else class_ious
    mean_iou = class_ious_avg.mean()
    
    return {
        'loss': avg_loss,
        'accuracy': accuracy,
        'mean_iou': mean_iou,
        'class_ious': class_ious_avg
    }

# ----------- Training Routine ------------
def train(data_dir='data/seg_train', batch_size=8, num_epochs=20, lr=1e-3, device=None, val_split=0.2):
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create dataset and split into train/validation
    full_dataset = SegmentationDataset(data_dir=data_dir)
    if len(full_dataset) == 0:
        print(f"ERROR: No data found in {data_dir}. Run generate_data() first!")
        return
    
    # Split dataset
    val_size = int(len(full_dataset) * val_split)
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    print(f"Loaded {len(full_dataset)} samples")
    print(f"Training samples: {train_size}, Validation samples: {val_size}")
    
    # Initialize model
    model = SimpleUNet(in_ch=3, out_ch=4).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    
    # Create checkpoint directory
    checkpoint_dir = 'data/checkpoints'
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    best_val_iou = 0.0
    best_epoch = 0
    
    # Training loop
    model.train()
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        num_batches = 0
        
        # Training phase
        for batch_idx, (images, masks) in enumerate(train_loader):
            images = images.to(device)
            masks = masks.to(device)
            
            # Forward pass
            optimizer.zero_grad()
            outputs = model(images)
            
            # Calculate loss
            loss = loss_fn(outputs, masks)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            num_batches += 1
            
            if (batch_idx + 1) % 10 == 0:
                print(f'Epoch [{epoch+1}/{num_epochs}], Batch [{batch_idx+1}/{len(train_loader)}], Loss: {loss.item():.4f}')
        
        avg_train_loss = epoch_loss / num_batches if num_batches > 0 else 0
        
        # Evaluation phase
        print(f'\nEvaluating epoch [{epoch+1}/{num_epochs}]...')
        val_metrics = evaluate(model, val_loader, device)
        
        print(f'Epoch [{epoch+1}/{num_epochs}] Summary:')
        print(f'  Train Loss: {avg_train_loss:.4f}')
        print(f'  Val Loss: {val_metrics["loss"]:.4f}')
        print(f'  Val Accuracy: {val_metrics["accuracy"]*100:.2f}%')
        print(f'  Val Mean IoU: {val_metrics["mean_iou"]*100:.2f}%')
        print(f'  Val Class IoUs: BG={val_metrics["class_ious"][0]*100:.2f}%, Road={val_metrics["class_ious"][1]*100:.2f}%, Lane={val_metrics["class_ious"][2]*100:.2f}%, Car={val_metrics["class_ious"][3]*100:.2f}%')
        
        # Save checkpoint after each epoch
        checkpoint_path = os.path.join(checkpoint_dir, f'epoch_{epoch+1:03d}.pt')
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss': avg_train_loss,
            'val_loss': val_metrics['loss'],
            'val_accuracy': val_metrics['accuracy'],
            'val_iou': val_metrics['mean_iou'],
        }, checkpoint_path)
        print(f'  Checkpoint saved: {checkpoint_path}')
        
        # Track best model
        if val_metrics['mean_iou'] > best_val_iou:
            best_val_iou = val_metrics['mean_iou']
            best_epoch = epoch + 1
            best_model_path = 'data/segmentation_model.pt'
            torch.save(model.state_dict(), best_model_path)
            print(f'  *** New best model! (IoU: {best_val_iou*100:.2f}%) saved to {best_model_path}')
        
        print()
    
    print(f'\nTraining completed!')
    print(f'Best model from epoch {best_epoch} with IoU: {best_val_iou*100:.2f}%')
    print(f'Final model saved to: data/segmentation_model.pt')
    
    return model

if __name__ == "__main__":
    # First generate data if it doesn't exist
    data_dir = 'data/seg_train'
    if not os.path.exists(data_dir) or len(glob.glob(os.path.join(data_dir, 'img_*.png'))) == 0:
        print("Generating training data...")
        generate_data(num_samples=2000, save_dir=data_dir)
    
    # Train the model
    print("\nStarting training...")
    train(data_dir=data_dir, batch_size=8, num_epochs=5)
    print("\nTraining completed!")
