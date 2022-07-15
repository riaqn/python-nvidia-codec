from nvidia_codec.utils import Screenshot, extract_stream_ptr
import torch
from datetime import timedelta
from PIL import Image


url = 'sample.mkv'


with torch.cuda.device(0):
    screenshot = Screenshot(url)    
    # print(screenshot.start_time, screenshot.duration)    
    arr = torch.empty((screenshot.height, screenshot.width, 3), dtype=torch.uint8, device='cuda')
    stream = torch.cuda.Stream()        
    print(f'using stream {extract_stream_ptr(stream)}')
    # print(arr.stride())
    with torch.cuda.stream(stream):
        screenshot.shoot(timedelta(seconds=3605), arr, extract_stream_ptr(stream))

        # print(arr.shape)
        k = arr.cpu().numpy()

    stream.synchronize()
    Image.fromarray(k).show()