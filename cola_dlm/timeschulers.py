import torch


class BaseTimeScheduler(object):
    def __init__(self, timestep_num, T=1000, cutoff=0.0):
        self.timestep_num = timestep_num
        self.cutoff = cutoff
        self.timesteps = torch.linspace(1, 0, timestep_num + 1, dtype=torch.float32)
        self.T = T

        self.dt = (1 / timestep_num)

    def get_adjusted_timestep(self, step_num, x_t=None):
        return self.timesteps[step_num] * self.T, self.dt


class ConstantShiftTimeScheduler(BaseTimeScheduler):
    def __init__(self, timestep_num, shift, T=1000):
        self.timesteps = torch.linspace(1 + shift, shift, timestep_num + 1, dtype=torch.float32)
        self.T = T

        self.dt = (1 / timestep_num)


class StepWiseOptimalTimeshiftTimeScheduler(BaseTimeScheduler):
    # arXiv: 2305.15583
    def __init__(self, timestep_num, shift_window_size, cutoff=0.3, T=1000):
        self.timestep_num = timestep_num
        self.cutoff = cutoff
        self.timesteps = torch.linspace(1, 0, timestep_num + 1, dtype=torch.float32)
        self.T = T

        self.candidate_timestep_shifts = torch.arange(-shift_window_size // 2 + 1, shift_window_size // 2 + 1).unsqueeze(0) / T

        self.dt = (1 / timestep_num)

    def get_adjusted_timestep(self, step_num, x_t):
        if (1 - step_num / self.timestep_num) <= self.cutoff or step_num == 0:
            return self.timesteps[step_num] * self.T, self.dt

        x_t_variance = x_t.var(dim=(1, 2)).unsqueeze(1).cpu()

        best_timestep_indices = torch.argmin(torch.abs(x_t_variance - self.candidate_timestep_shifts - self.timesteps[step_num]), dim=1)
        best_timestep = self.timesteps[step_num] + self.candidate_timestep_shifts[0, best_timestep_indices]

        return best_timestep * self.T, self.dt


class DirectVarianceTimeshiftTimeScheduler(BaseTimeScheduler):
    def __init__(self, timestep_num, max_shift=0.3, cutoff=0.3, T=1000):
        self.timestep_num = timestep_num
        self.cutoff = cutoff
        self.timesteps = torch.linspace(1, 0, timestep_num + 1, dtype=torch.float32)
        self.T = T
        self.max_shift = max_shift

        self.dt = (1 / timestep_num)


    def get_adjusted_timestep(self, step_num, x_t):
        if (1 - step_num / self.timestep_num) <= self.cutoff or step_num == 0:
            return self.timesteps[step_num] * self.T, self.dt

        x_t_variance = x_t.var(dim=(1, 2)).cpu()

        time_shift = x_t_variance.clamp(self.timesteps[step_num] - self.max_shift, self.timesteps[step_num] + self.max_shift)

        return time_shift * self.T, self.dt
