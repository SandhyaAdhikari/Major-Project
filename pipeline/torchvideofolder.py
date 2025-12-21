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
                 num_frames: int = 30,          # Consecutive frames to extract
                 video_extensions: Tuple[str] = ('.mp4', '.avi', '.mov', '.mkv')):
        
        self.target_dir = target_dir
        self.transform = transform
        self.num_frames = num_frames
        
        self.paths = [p for p in pathlib.Path(target_dir).glob("*/*") 
                     if p.suffix.lower() in video_extensions]
        
        if not self.paths:
            raise FileNotFoundError(f"No videos found in {target_dir}")

        self.classes = sorted(list(set(p.parent.name for p in self.paths)))
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}

    def load_video_frames(self, index: int) -> List[Image.Image]:
        video_path = str(self.paths[index])
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            return []

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # ✅ STRATEGY: Continuous Sampling for AI Detection
        # Instead of spreading frames out, we pick a random block of time.
        if total_frames > self.num_frames:
            # Pick a random starting point that allows for a full sequence
            max_start = total_frames - self.num_frames
            start_frame = np.random.randint(0, max_start)
        else:
            # Video is too short, start from the beginning
            start_frame = 0

        frames = []
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        
        # Read 'num_frames' consecutively
        for _ in range(self.num_frames):
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(frame))
            
        cap.release()
        return frames

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        frame_list = self.load_video_frames(index)
        
        if len(frame_list) == 0:
            return self.__getitem__((index + 1) % len(self))

        class_name = self.paths[index].parent.name
        class_idx = self.class_to_idx[class_name]

        if self.transform:
            transformed_frames = [self.transform(frame) for frame in frame_list]
        else:
            # Fallback to simple tensor conversion
            transformed_frames = [torch.from_numpy(np.array(f)).permute(2, 0, 1).float() / 255.0 for f in frame_list]

        # ✅ ENSURE FIXED T: Padding if video ended early (e.g., corrupt file)
        T = len(transformed_frames)
        if T < self.num_frames:
            pad_size = self.num_frames - T
            # If empty, this shouldn't happen due to the check above, but for safety:
            last_frame = transformed_frames[-1] if T > 0 else torch.zeros_like(transformed_frames[0])
            transformed_frames.extend([last_frame.clone() for _ in range(pad_size)])
        elif T > self.num_frames:
            transformed_frames = transformed_frames[:self.num_frames]

        # Shape: (T, C, H, W)
        video_tensor = torch.stack(transformed_frames) 
        # Final Shape for 3D CNNs: (C, T, H, W)
        video_tensor = video_tensor.permute(1, 0, 2, 3) 
        
        return video_tensor, class_idx



