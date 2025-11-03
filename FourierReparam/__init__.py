import torch
import torch.nn as nn
import math

class FourierReparam(nn.Module):
    def __init__(self, in_features:int, out_features:int, phase_num:int = 4, omega_num:int = 16)->None:
        super().__init__()
        phi = torch.linspace(0., 2*math.pi*(phase_num-1)/phase_num, phase_num)
        phi = phi.repeat_interleave(2*omega_num)
        low_omega = torch.linspace(1./omega_num, 1., omega_num)
        high_omega = torch.arange(1, omega_num+1)
        omega = torch.cat((low_omega, high_omega))
        omega = omega.repeat(phase_num)

        Tmax = 2.*math.pi*omega_num
        z = torch.linspace(-0.5*Tmax, 0.5*Tmax, in_features)

        self.B = torch.stack([torch.cos(omega*zi + phi) for zi in z], dim = 1)

        b_norm2 = torch.sum(self.B**2, dim = 1)
        range_uniform = torch.sqrt(6./b_norm2/(2*omega_num*phase_num))
        self.Lambda = torch.stack([range_uniform*(2.*torch.rand(2*omega_num*phase_num) - 1.) for _ in range(out_features)])

        self.B = nn.Parameter(self.B, requires_grad = False)
        self.Lambda = nn.Parameter(self.Lambda, requires_grad = True)
        self.bias = nn.Parameter(torch.zeros(out_features), requires_grad = True)

    def forward(self, x:torch.Tensor)->torch.Tensor:
        return x@((self.Lambda@self.B).T) + self.bias