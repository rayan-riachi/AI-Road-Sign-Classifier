# Learning script (not part of the pipeline): one convolution done on small numbers
# so I could check it by hand.
# Kernel [[1,0],[0,1]] on a 3x3 image, no padding:
#   [[1,2],[4,5]] -> 1+5 = 6     [[2,3],[5,6]] -> 2+6 = 8
#   [[4,5],[7,8]] -> 4+8 = 12    [[5,6],[8,9]] -> 5+9 = 14
# Output is 2x2 = (3-2+1) x (3-2+1). That's why model_CNN.py uses padding=1.

import torch
import torch.nn.functional as F

# [1, 3, 3] = [channels, height, width]
image = torch.tensor([
    [[1., 2., 3.],
     [4., 5., 6.],
     [7., 8., 9.]]
])

# [1, 2, 2] = [in channels, kernel h, kernel w]
kernel = torch.tensor([
    [[1., 0.],
     [0., 1.]]
])

# conv2d wants 4-D: input [batch, in_ch, H, W], weight [out_ch, in_ch, kH, kW]
output = F.conv2d(
    image.unsqueeze(0),   # [1, 1, 3, 3]
    kernel.unsqueeze(0)   # [1, 1, 2, 2]
)

print(output)        # [[6, 8], [12, 14]]

print(image.shape)
print(image)
