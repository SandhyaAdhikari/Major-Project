from torchvision import transforms
from pipeline.torchvideofolder import find_classes, ImageFolderCustom,VideoFolderCustom
import matplotlib.pyplot as plt
import torchvision.transforms.functional as F

# Define transforms (applied to every frame individually)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

dataset = VideoFolderCustom(
    target_dir="./dataset",
    transform=transform,
    clip_duration=1.0 # Will extract 1 second clips
)

# The output shape of x will be [Batch_Size, Time(Frames), Channels, Height, Width]
# e.g., [1, 30, 3, 224, 224] for a 30fps video
img, label = dataset[0] 

frame0=img[0]  # First frame of the video clip
print(f"Video clip shape: {img.shape}")
print(f"Label: {label}")
frame0 = F.to_pil_image(frame0)  # Convert tensor → PIL
plt.imshow(frame0)
plt.axis("off")
plt.show()