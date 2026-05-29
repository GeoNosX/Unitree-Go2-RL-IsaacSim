import warnings
warnings.filterwarnings('ignore')
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

log_path = '/workspace/IsaacLab/logs/rsl_rl/unitree_go2_rough/2026-05-28_19-17-38'

print(f"Loading training data from: {log_path.split('/')[-1]}")
ea = EventAccumulator(log_path)
ea.Reload()

reward_tag = None
for tag in ea.Tags()['scalars']:
    if 'mean' in tag.lower() and 'reward' in tag.lower():
        reward_tag = tag
        break

if reward_tag:
    print(f"Found data for: {reward_tag}. Plotting...")
    events = ea.Scalars(reward_tag)
    steps = [e.step for e in events]
    rewards = [e.value for e in events]

    plt.figure(figsize=(10, 6))
    plt.plot(steps, rewards, label='Mean Reward', color='#2ca02c', linewidth=2)
    plt.title('Unitree Go2 Training Progress (Forward-Only Rules)')
    plt.xlabel('Iterations')
    plt.ylabel('Mean Reward')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    
    # Save it directly into the current portfolio folder
    plt.savefig('training_progress_forward.png', bbox_inches='tight')
    print("✅ Success! Image saved to current directory.")
else:
    print("❌ Could not find mean reward data.")
