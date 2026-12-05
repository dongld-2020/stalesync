import torch

# Kiểm tra xem CUDA (GPU) có khả dụng không
print("GPU có sẵn không?:", torch.cuda.is_available())

# Đếm số lượng GPU
print("Số lượng GPU:", torch.cuda.device_count())

# In tên của từng GPU
if torch.cuda.is_available():
  for i in range(torch.cuda.device_count()):
    print(f"GPU {i}: {torch.cuda.get_device_name(i)}")