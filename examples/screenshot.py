from numpy import extract
from nvidia_codec.utils import Screenshot, extract_stream_ptr
import torch
from datetime import timedelta
from PIL import Image

import cupy


url = 'sample.mkv'
screenshot = Screenshot(url)
print(screenshot.start_time, screenshot.duration)
cuda = torch.device('cuda:1')
stream = torch.cuda.Stream()


arr = torch.empty((screenshot.height, screenshot.width, 3), dtype=torch.uint8, device=cuda)
with torch.cuda.device(cuda):
    with cupy.cuda.Device(1):
        with torch.cuda.stream(stream):
            with cupy.cuda.ExternalStream(extract_stream_ptr(stream)):
                screenshot.shoot(timedelta(minutes=60), arr)
                print(arr.shape)
                k = arr.cpu().numpy()
                Image.fromarray(k).show()
