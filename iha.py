import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import matplotlib.patches as patches
from matplotlib import cm
import time


class UAV:
    def __init__(self, start_pos, max_speed=2.5, dt=0.1):
        self.position = np.array(start_pos, dtype=float)
        self.velocity = np.array([0.0, 0.0], dtype=float)
        self.max_speed = max_speed
        self.dt = dt
        self.path = [self.position.copy()]
        self.battery = 100.0
        self.energy_consumption = []
        self.control_signals = []

    def update(self, acceleration, wind_force):
        speed = np.linalg.norm(self.velocity)
        energy_use = 0.1 * speed + 0.05 * np.linalg.norm(acceleration)
        self.battery = max(0, self.battery - energy_use * self.dt)
        self.energy_consumption.append(energy_use)
        self.control_signals.append(np.linalg.norm(acceleration))

        self.velocity += (acceleration + wind_force) * self.dt
        speed = np.linalg.norm(self.velocity)
        if speed > self.max_speed:
            self.velocity *= (self.max_speed / speed)
        self.position += self.velocity * self.dt
        self.path.append(self.position.copy())
        return self.position.copy()

class PIDController:
    def __init__(self, Kp=1.5, Ki=0.04, Kd=0.3, dt=0.1):
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.dt = dt
        self.prev_error = np.zeros(2)
        self.integral = np.zeros(2)
        self.history = []

    def compute(self, setpoint, current_position):
        error = setpoint - current_position
        self.history.append(np.linalg.norm(error))
        P = self.Kp * error
        self.integral += error * self.dt
        I = self.Ki * self.integral
        D = self.Kd * (error - self.prev_error) / self.dt
        self.prev_error = error
        return P + I + D

class WindEffect:
    def __init__(self, intensity=0.5, variability=0.1):
        self.intensity = intensity
        self.variability = variability
        self.current_wind = np.zeros(2)

    def update(self):
        self.current_wind += np.random.uniform(-1, 1, 2) * self.variability
        if np.linalg.norm(self.current_wind) > self.intensity:
            self.current_wind *= (self.intensity / np.linalg.norm(self.current_wind))
        return self.current_wind.copy()

class Terrain:
    def __init__(self, size=(20, 20), resolution=0.5):
        self.size = size
        self.resolution = resolution
        self.x = np.arange(0, size[0], resolution)
        self.y = np.arange(0, size[1], resolution)
        self.X, self.Y = np.meshgrid(self.x, self.y)
        self.Z = self.generate_terrain()

    def generate_terrain(self):
        Z = np.zeros_like(self.X)
        for freq in [0.05, 0.1, 0.2]:
            Z += 1/freq * np.sin(freq*self.X) * np.cos(freq*self.Y)
        return (Z - Z.min()) / (Z.max() - Z.min()) * 5

    def get_height(self, x, y):
        idx_x = np.argmin(np.abs(self.x - x))
        idx_y = np.argmin(np.abs(self.y - y))
        return self.Z[idx_y, idx_x]

class PerformanceMetrics:
    def __init__(self):
        self.start_time = time.time()
        self.errors = []
        self.distances = []

    def record(self, error, distance):
        self.errors.append(error)
        self.distances.append(distance)

    def calculate(self, path):
        elapsed = time.time() - self.start_time
        total_distance = sum(self.distances)
        avg_speed = total_distance / elapsed if elapsed > 0 else 0
        return {
            "total_time": elapsed,
            "total_distance": total_distance,
            "avg_speed": avg_speed,
            "max_error": max(self.errors) if self.errors else 0,
            "final_error": self.errors[-1] if self.errors else 0,
            "path_efficiency": np.linalg.norm(path[0] - path[-1]) / total_distance if total_distance > 0 else 0
        }


start_pos = [1, 1]
targets = [[5, 5], [10, 3], [8, 8], [15, 12], [2, 10]]
current_target_idx = 0
total_time = 50.0
dt = 0.1
steps = int(total_time / dt)

terrain = Terrain()
uav = UAV(start_pos, max_speed=3.0, dt=dt)
pid = PIDController(dt=dt)
wind = WindEffect()
metrics = PerformanceMetrics()


fig = plt.figure(figsize=(10, 8))
ax_main = fig.add_subplot(111)
ax_main.set_title('İHA Rota Takip Simülasyonu')
ax_main.set_xlim(0, 20)
ax_main.set_ylim(0, 20)
ax_main.set_xlabel("X (m)")
ax_main.set_ylabel("Y (m)")
ax_main.grid(True)

contour = ax_main.contourf(terrain.X, terrain.Y, terrain.Z, cmap='terrain', alpha=0.6, levels=20)
fig.colorbar(contour, ax=ax_main, label='Yükseklik (m)')

for i, target in enumerate(targets):
    ax_main.plot(target[0], target[1], 'o', color='red' if i == 0 else 'orange')

drone_icon = patches.Circle((start_pos[0], start_pos[1]), radius=0.3, color='blue')
ax_main.add_patch(drone_icon)
path_line, = ax_main.plot([], [], 'b-', linewidth=1.5)

info_text = ax_main.text(0.02, 0.90, '', transform=ax_main.transAxes,
                         fontsize=8, bbox=dict(facecolor='white', alpha=0.7))
metric_text = ax_main.text(1.05, 0.75, 'Simülasyon Başlıyor...',
                           transform=ax_main.transAxes, fontsize=10,
                           verticalalignment='top', bbox=dict(facecolor='white', alpha=0.7))

time_data, battery_data, error_data, distance_data = [], [], [], []
wind_speed_data = []

wind_force_display = np.array([0.0, 0.0])

def init_animation():
    drone_icon.center = (start_pos[0], start_pos[1])
    path_line.set_data([], [])
    info_text.set_text('')
    metric_text.set_text('Simülasyon Başlıyor...')
    return drone_icon, path_line, info_text, metric_text

def update_metrics_display():
    m = metrics.calculate(np.array(uav.path))
    return (
        f"Süre: {m['total_time']:.1f}s\n"
        f"Mesafe: {m['total_distance']:.1f}m\n"
        f"Ort. Hız: {m['avg_speed']:.2f}m/s\n"
        f"Son Hata: {m['final_error']:.2f}m\n"
        f"Verimlilik: {m['path_efficiency']:.1%}\n"
        f"Batarya: {uav.battery:.1f}%"
    )

def animate(frame):
    global current_target_idx, wind_force_display
    wind_force = wind.update()
    wind_force_display = wind_force.copy()
    control_force = pid.compute(np.array(targets[current_target_idx]), uav.position)
    current_pos = uav.update(control_force, wind_force)
    dist_to_target = np.linalg.norm(np.array(targets[current_target_idx]) - current_pos)
    metrics.record(dist_to_target, np.linalg.norm(uav.velocity * dt))

    if dist_to_target < 0.5:
        current_target_idx = (current_target_idx + 1) % len(targets)

    t_val = frame * dt
    time_data.append(t_val)
    battery_data.append(uav.battery)
    error_data.append(dist_to_target)
    distance_data.append(sum(metrics.distances))
    wind_speed_data.append(np.linalg.norm(wind_force_display))

    path = np.array(uav.path)
    drone_icon.center = (current_pos[0], current_pos[1])
    path_line.set_data(path[:, 0], path[:, 1])
    info_text.set_text(
        f"Hedef: {current_target_idx+1}/{len(targets)} ({targets[current_target_idx][0]}, {targets[current_target_idx][1]})\n"
        f"Pozisyon: ({current_pos[0]:.1f}, {current_pos[1]:.1f}) m\n"
        f"Hız: {np.linalg.norm(uav.velocity):.1f} m/s\n"
        f"Rüzgar: ({wind_force_display[0]:.2f}, {wind_force_display[1]:.2f}) m/s²\n"
        f"Hedefe Uzaklık: {dist_to_target:.2f} m\n"
        f"Batarya: {uav.battery:.1f}%"
    )
    metric_text.set_text(update_metrics_display())
    return drone_icon, path_line, info_text, metric_text

ani = FuncAnimation(fig, animate, frames=steps,
                    init_func=init_animation, blit=True, interval=dt*1000, repeat=False)

plt.tight_layout()
plt.show()



plt.figure("Yol - Zaman")
plt.plot(time_data, distance_data, 'b-')
plt.title("Yol - Zaman Grafiği")
plt.xlabel("Zaman (s)")
plt.ylabel("Kat edilen yol (m)")
plt.grid(True)
plt.show(block=False)


plt.figure("Batarya - Zaman")
plt.plot(time_data, battery_data, 'g-')
plt.title("Batarya - Zaman Grafiği")
plt.xlabel("Zaman (s)")
plt.ylabel("Batarya (%)")
plt.grid(True)
plt.show(block=False)


plt.figure("Hata - Zaman")
plt.plot(time_data, error_data, 'r-')
plt.title("Hedef Hatası - Zaman Grafiği")
plt.xlabel("Zaman (s)")
plt.ylabel("Hata (m)")
plt.grid(True)
plt.show(block=False)


plt.figure("Rüzgar Hızı - Zaman")
plt.plot(time_data, wind_speed_data, 'm-')
plt.title("Rüzgar Hızı - Zaman Grafiği")
plt.xlabel("Zaman (s)")
plt.ylabel("Rüzgar Hızı (m/s)")
plt.grid(True)
plt.show(block=False)


final_metrics = metrics.calculate(np.array(uav.path))
plt.figure("Performans Metrikleri")
plt.axis("off")
plt.text(0.1, 0.8,
         f"=== FİNAL PERFORMANS METRİKLERİ ===\n"
         f"Süre: {final_metrics['total_time']:.1f} s\n"
         f"Toplam Mesafe: {final_metrics['total_distance']:.1f} m\n"
         f"Ortalama Hız: {final_metrics['avg_speed']:.2f} m/s\n"
         f"Maksimum Hata: {max(error_data):.2f} m\n"
         f"Son Hata: {final_metrics['final_error']:.2f} m\n"
         f"Yol Verimliliği: {final_metrics['path_efficiency']:.1%}\n"
         f"Batarya: {uav.battery:.1f} %",
         fontsize=12, family="monospace")
plt.show()
