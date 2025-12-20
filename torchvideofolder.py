#creating own ImageFolder function
#############################################################

import os
import pathlib
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from typing import Tuple, Dict ,List
import cv2
from typing import Tuple, List, Optional, Callable
import cv2
import numpy as np


#if we pass a file path it should return class name as a list and turn it into dictionary


def find_classes(directory:str) -> Tuple[List[str], Dict[str,int]]:

  """Finds the class folder names in a target directory."""

  #1 get class name by scanning the target directory

  classes=sorted(entry.name for entry in os.scandir(directory) if entry.is_dir())

  # raise error if class names could not be found

  if not classes:
    raise FileNotFoundError(f"Couldn't find any classes in {directory}")

  #create a dictionary of index labels

  class_to_idx={class_name:i for i,class_name in enumerate(classes)}

  return classes,class_to_idx


#creating our own image folder



class ImageFolderCustom(Dataset):

  #initialize our custom dataset
  def __init__(self,
               target_dir:str,
               transform=None):
    self.paths= list(pathlib.Path(target_dir).glob("*/*.jpg")) ### need multiple format support for videos
    self.transform=transform
    self.classes, self.class_to_idx=find_classes(target_dir)

  #! need to load frames instead of images for video folder maybe merge multiple frames into a single tensor
  def load_image(self,index:int) -> Image.Image:
    "Loads and returns PIL image."
    image_path=self.paths[index]

    return Image.open(image_path)
  
  def __len__(self)->int:
    """returns the total number of samples."""
    return len(self.paths)

  def __getitem__(self,index:int)->Tuple[torch.Tensor,int]:
    """returns one sample of data, data and label (x,y)"""

    img=self.load_image(index)
    class_name=self.paths[index].parent.name
    class_idx=self.class_to_idx[class_name]

    if self.transform:
      return self.transform(img), class_idx

    else:
      return img,class_idx





class VideoFolderCustom(Dataset):
    def __init__(self,
                 target_dir: str,
                 transform: Optional[Callable] = None,
                 clip_duration: float = 1.0,  # ADDED: How many seconds of video to grab
                 video_extensions: Tuple[str] = ('.mp4', '.avi', '.mov', '.mkv')): # ADDED: Support multiple formats
        
        self.target_dir = target_dir
        self.transform = transform
        self.clip_duration = clip_duration
        
        # REPLACED: .glob("*/*.jpg") -> Recursive search for multiple video extensions
        # We search for any file ending in the extensions list
        self.paths = [p for p in pathlib.Path(target_dir).glob("*/*") if p.suffix.lower() in video_extensions]
        
        if not self.paths:
            raise FileNotFoundError(f"No videos found in {target_dir} with extensions {video_extensions}")

        self.classes, self.class_to_idx = find_classes(target_dir)

    # REPLACED: load_image -> load_video_frames
    # This function now handles the complex logic of opening a video and extracting specific frames
    def load_video_frames(self, index: int) -> List[Image.Image]:
        video_path = str(self.paths[index])
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            # Error handling if video is corrupt
            return []

        # 1. Get Video Properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if fps <= 0: fps = 25.0 # Fallback if FPS metadata is missing
        
        # 2. Calculate how many frames we need for the requested duration
        frames_needed = int(fps * self.clip_duration)
        
        # 3. Determine start and end points
        # If video is shorter than the requested duration, we take everything
        if total_frames <= frames_needed:
            start_frame = 0
            end_frame = total_frames
        else:
            # If video is longer, we randomly select a start point to get a random 1-second clip
            # (You can change this to always start at 0 if you don't want randomness)
            max_start = total_frames - frames_needed
            start_frame = np.random.randint(0, max_start)
            end_frame = start_frame + frames_needed

        # 4. Extract the Frames
        frames = []
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame) # Seek to start
        
        for _ in range(end_frame - start_frame):
            ret, frame = cap.read()
            if not ret:
                break
            # Convert BGR (OpenCV default) to RGB (PIL/PyTorch default)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # Convert to PIL Image to maintain compatibility with Torchvision transforms
            frames.append(Image.fromarray(frame))
            
        cap.release()
        return frames

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        """
        Returns:
            frames: Tensor of shape (C, T, H, W) or (T, C, H, W) depending on transform
            class_idx: int
        """
        # Load the list of PIL images (frames)
        frame_list = self.load_video_frames(index)
        
        # Handle edge case where video load failed
        if len(frame_list) == 0:
            # Recursively try the next index if current one fails
            return self.__getitem__((index + 1) % len(self))

        class_name = self.paths[index].parent.name
        class_idx = self.class_to_idx[class_name]

        # REPLACED: Transform logic
        # Standard image transforms (like Resize, ToTensor) usually expect a single image.
        # For video, we must apply the transform to *every frame* identically.
        if self.transform:
            # Apply transform to each frame individually
            transformed_frames = [self.transform(frame) for frame in frame_list]
            
            # Stack frames into a single tensor
            # Result is usually (Time, Channels, Height, Width) -> (T, C, H, W)
            video_tensor = torch.stack(transformed_frames) 
            
            # OPTIONAL: Many 3D CNNs (like C3D, R(2+1)D) expect (Channels, Time, Height, Width)
            # If your model needs that, uncomment the line below:
            # video_tensor = video_tensor.permute(1, 0, 2, 3) 
            
            return video_tensor, class_idx
        
        else:
            # If no transform, just return list of PIL images (or stack them if you prefer)
            return frame_list, class_idx



