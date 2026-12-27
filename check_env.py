import torch
import ultralytics

print("torch:", torch.__version__)
print("cuda:", torch.cuda.is_available())
print("ultralytics:", ultralytics.__version__)