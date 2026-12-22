import torch
import os
# JSTARS revision copy: import the local phys_constraints copy (was experiments_ivb.*).
# Training logic is unchanged; the criterion may be the heteroscedastic Gaussian NLL
# (it receives the raw (B,2) output); val_mse on the mean column is logged in addition.
from phys_constraints import compute_phys_loss_for_batch, evaluate_phys_loss, mean_output

def train_model(model, x_train, x_train_coords, y_train, 
                x_val, x_val_coords, y_val, 
                criterion, optimizer, num_epochs, batch_size, patience, 
                exp_folder, weight_scheme=None, device='cpu',
                phys_train_loader=None, phys_val_loader=None,
                lambda_phys=0.0, beta=1.0):
    """
    训练模型
    
    Parameters:
    model: CNN模型
    x_train: 训练图像数据 [samples, height, width, channels]
    x_train_coords: 训练集位置信息 [samples, 3]
    y_train: 训练集标签
    x_val: 验证图像数据
    x_val_coords: 验证集位置信息
    y_val: 验证集标签
    """
    # 转换为tensor并移动到设备
    x_train = torch.tensor(x_train, dtype=torch.float32).to(device)
    x_train_coords = torch.tensor(x_train_coords, dtype=torch.float32).to(device)
    y_train = torch.tensor(y_train, dtype=torch.float32).to(device)
    
    x_val = torch.tensor(x_val, dtype=torch.float32).to(device)
    x_val_coords = torch.tensor(x_val_coords, dtype=torch.float32).to(device)
    y_val = torch.tensor(y_val, dtype=torch.float32).to(device)
    
    # 记录训练历史
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_data_loss': [],
        'train_phys_loss': [],
        'val_data_loss': [],
        'val_phys_loss': [],
        'val_mse': [],
        'best_epoch': 0
    }
    
    best_val_loss = float('inf')
    patience_counter = 0
    
    # 使用 DataParallel
    model = torch.nn.DataParallel(model).to(device)
    
    for epoch in range(num_epochs):
        # 训练阶段
        model.train()
        running_loss = 0.0
        running_data_loss = 0.0
        running_phys_loss = 0.0
        if phys_train_loader is not None:
            phys_train_loader.reset()
        
        for i in range(0, len(x_train), batch_size):
            batch_end = min(i + batch_size, len(x_train))
            # 准备批次数据
            inputs = x_train[i:batch_end].permute(0, 3, 1, 2)  # 调整通道顺序
            coords = x_train_coords[i:batch_end]  # 位置信息
            labels = y_train[i:batch_end].reshape(-1, 1)
            
            # 前向传播和反向传播
            optimizer.zero_grad()
            outputs = model(inputs, coords)  # 传入位置信息
            data_loss = criterion(outputs, labels)
            phys_loss = torch.tensor(0.0, device=device)
            if phys_train_loader is not None and lambda_phys > 0:
                phys_batch = phys_train_loader.next_batch(device=device)
                phys_loss = compute_phys_loss_for_batch(model, phys_batch, beta=beta)
            loss = data_loss + lambda_phys * phys_loss
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            running_loss += loss.item()
            running_data_loss += data_loss.item()
            running_phys_loss += phys_loss.item()
        
        # 计算平均训练损失
        epoch_loss = running_loss * batch_size / len(x_train)
        epoch_data_loss = running_data_loss * batch_size / len(x_train)
        epoch_phys_loss = running_phys_loss * batch_size / len(x_train)
        history['train_loss'].append(epoch_loss)
        history['train_data_loss'].append(epoch_data_loss)
        history['train_phys_loss'].append(epoch_phys_loss)
        
        # 验证阶段
        model.eval()
        with torch.no_grad():
            val_outputs = model(x_val.permute(0, 3, 1, 2), x_val_coords)
            val_data_loss = criterion(val_outputs, y_val.reshape(-1, 1))
            val_phys_loss = torch.tensor(
                evaluate_phys_loss(
                    model=model,
                    phys_loader=phys_val_loader,
                    beta=beta,
                    device=device,
                ),
                dtype=torch.float32,
                device=device,
            )
            val_loss = val_data_loss + lambda_phys * val_phys_loss
            history['val_loss'].append(val_loss.item())
            history['val_data_loss'].append(val_data_loss.item())
            history['val_phys_loss'].append(val_phys_loss.item())
            history['val_mse'].append(
                torch.mean((mean_output(val_outputs) - y_val.reshape(-1, 1)) ** 2).item())
        
        # 打印训练进度
        print(f'Epoch {epoch+1}/{num_epochs}')
        print(
            f'Train Loss: {epoch_loss:.4f} '
            f'(L_data={epoch_data_loss:.4f}, L_phys={epoch_phys_loss:.4f}) | '
            f'Val Loss: {val_loss.item():.4f} '
            f'(L_data={val_data_loss.item():.4f}, L_phys={val_phys_loss.item():.4f})'
        )
        
        # 早停检查
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            history['best_epoch'] = epoch
            patience_counter = 0
            # 保存最佳模型
            torch.save(model.state_dict(), os.path.join(exp_folder, 'best_model.pth'))
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f'Early stopping at epoch {epoch+1}')
                break
    
    # 加载最佳模型
    model.load_state_dict(torch.load(os.path.join(exp_folder, 'best_model.pth')))
    
    return model, history