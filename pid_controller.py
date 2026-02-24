import time

class PIDController:
    def __init__(self, kp, ki, kd, setpoint=0, output_limits=(None, None)):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.setpoint = setpoint
        self.output_limits = output_limits
        
        self.proportional = 0
        self.integral = 0
        self.derivative = 0
        
        self.last_time = time.time()
        self.last_error = 0

    def calculate(self, current_value):
        now = time.time()
        dt = now - self.last_time
        if dt <= 0.0:
            dt = 1e-16
            
        error = self.setpoint - current_value
        
        self.proportional = self.kp * error
        self.integral += self.ki * error * dt
        self.derivative = self.kd * (error - self.last_error) / dt
        
        output = self.proportional + self.integral + self.derivative
        
        min_out, max_out = self.output_limits
        if min_out is not None:
            output = max(min_out, output)
        if max_out is not None:
            output = min(max_out, output)
            
        self.last_error = error
        self.last_time = now
        
        return output
