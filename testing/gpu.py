#to test if your device has a GPU available for PyTorch
import torch 

if torch.cuda.is_available():
    device = torch.device("cuda")
    print("GPU is available. Using GPU.")

else :
    device = torch.device("cpu")
    print("GPU is not available. Using CPU.")