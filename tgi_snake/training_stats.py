"""Training statistics for one completed environment-map round."""
import time


def mean_or_none(total, count):
    return total / count if count else None


def format_mean(value):
    return "N/A" if value is None else f"{value:.6f}"


def format_round_report(report):
    rounds = report["round_index"]
    count = report["episodes"]
    successes = report["successes"]
    total = report["total_episodes"]
    total_successes = report["total_successes"]
    return "\n".join([
        f"========== MAP ROUND {rounds} COMPLETE ==========",
        f"Map: seed={report['map_seed']} length={report['length']:.2f}m "
        f"bends={report['bends']} | {'fixed' if report['fixed_map'] else 'random'} "
        f"| mode={report.get('terrain_mode', 'obstacles')} | physics={report.get('physics_hz', 1000)}Hz",
        f"Training: iterations={report['iteration']}/{report['iterations']} "
        f"phase={report['phase']} | elapsed={report['elapsed']:.1f}s "
        f"(round={report['round_seconds']:.1f}s)",
        f"Episodes: {count} | success={successes}/{count} "
        f"({100 * successes / max(1, count):.2f}%) "
        f"| failure={report['failures']} | timeout={report['timeouts']}",
        f"Reasons: base_fall={report.get('base_falls', 0)} | track_fall={report.get('track_falls', 0)} "
        f"| outside={report.get('outside', 0)} | stuck={report.get('stuck', 0)}",
        f"Task: mean_peak_progress={format_mean(report.get('mean_peak_progress'))} "
        f"| roll_cost={format_mean(report.get('roll_cost'))} "
        f"| collision_cost={format_mean(report.get('collision_cost'))} "
        f"| effort_cost={format_mean(report.get('effort_cost'))} "
        f"| slip_cost={format_mean(report.get('slip_cost'))}",
        f"Wall contact: mean={format_mean(report.get('wall_force_mean_n'))}N "
        f"| peak={format_mean(report.get('wall_force_peak_n'))}N "
        f"| cost={format_mean(report.get('wall_force_cost'))}",
        f"Run total: episodes={total} success={total_successes}/{total} "
        f"({100 * total_successes / max(1, total):.2f}%)",
        f"Real reward: episode_mean={format_mean(report['episode_reward'])} "
        f"| step_mean={format_mean(report['step_reward'])} "
        f"| mean_episode_steps={format_mean(report['episode_steps'])}",
        f"World model: loss={format_mean(report['world_loss'])} "
        f"| state_mse={format_mean(report['state_loss'])} "
        f"| normalized_force_mse={format_mean(report['force_loss'])} "
        f"| wall_force_mse={format_mean(report.get('wall_force_loss'))} "
        f"| updates={report['world_updates']}",
        f"Actor: loss={format_mean(report['actor_loss'])} "
        f"| imagined_return={format_mean(report['imagined_return'])} "
        f"| updates={report['actor_updates']}",
        f"Critic: loss={format_mean(report['critic_loss'])} "
        f"| updates={report['critic_updates']}",
        f"Replay: {report['replay_size']}/{report['replay_capacity']} "
        f"| maps={report['replay_maps']} | total_transitions={report['transitions']} "
        f"| round_transitions={report['round_transitions']} "
        f"| transitions/s={report['throughput']:.1f}",
        "================================================",
    ])


class TrainingStats:
    def __init__(self, num_envs, device):
        import torch

        self.torch = torch
        self.episode_returns = torch.zeros(num_envs, device=device)
        # Successes, failures, timeouts, return sum, length sum, step reward sum.
        self.outcomes = torch.zeros(6, device=device)
        self.task = torch.zeros(11, device=device)
        self.wall_peak = torch.zeros((), device=device)
        self.peak_progress = torch.zeros(num_envs, device=device)
        # World total, state MSE, force MSE, actor loss, critic loss.
        self.losses = torch.zeros(6, device=device)
        self.wall_updates = 0
        self.world_updates = 0
        self.actor_updates = 0
        self.critic_updates = 0
        self.total_episodes = 0
        self.total_successes = 0
        self.last_transitions = 0
        self.started = time.monotonic()
        self.round_started = self.started

    def record_step(self, rewards, active, terminal, done, success, steps,
                    result=None, stuck=None, goal_station=None, wall_force=None):
        torch = self.torch
        completed = active & done
        step_rewards = torch.where(active, rewards.detach(), 0.0)
        self.episode_returns += step_rewards
        self.outcomes += torch.stack((
            (completed & success).sum(),
            (completed & ~success & terminal).sum(),
            (completed & ~terminal).sum(),
            torch.where(completed, self.episode_returns, 0.0).sum(),
            torch.where(completed, steps, 0).sum(),
            step_rewards.sum(),
        ))
        self.episode_returns.masked_fill_(completed, 0.0)
        if result is not None:
            progress = ((result.progress - 1.15) / (goal_station - 1.15)).clamp(0, 1)
            self.peak_progress = torch.maximum(self.peak_progress, torch.where(active, progress, 0.0))
            base = completed & result.base_fall
            track = completed & ~base & result.track_fall
            outside = completed & ~base & ~track & result.outside
            self.task += torch.stack((
                base.sum(), track.sum(), outside.sum(), (completed & stuck).sum(),
                torch.where(completed, self.peak_progress, 0.0).sum(),
                torch.where(active, result.roll_cost, 0.0).sum(),
                torch.where(active, result.collision_cost, 0.0).sum(),
                torch.where(active, result.effort_cost, 0.0).sum(),
                torch.where(active, result.slip_cost, 0.0).sum(),
                torch.where(active, wall_force, 0.0).sum(),
                torch.where(active, result.wall_force_cost, 0.0).sum(),
            ))
            self.peak_progress.masked_fill_(completed, 0.0)
            self.wall_peak = torch.maximum(self.wall_peak, torch.where(active, wall_force, 0.0).max())

    def record_world(self, loss, state_loss, force_loss, wall_loss=None):
        self.losses[:3] += self.torch.stack((
            loss.detach(), state_loss.detach(), force_loss.detach(),
        ))
        self.world_updates += 1
        if wall_loss is not None:
            self.losses[5] += wall_loss.detach()
            self.wall_updates += 1

    def record_actor(self, loss):
        self.losses[3] += loss.detach()
        self.actor_updates += 1

    def record_critic(self, loss):
        self.losses[4] += loss.detach()
        self.critic_updates += 1

    def finish_round(self, history, **context):
        # Only transfer training statistics to the CPU at the round boundary.
        success, failure, timeout, returns, lengths, rewards = self.outcomes.tolist()
        world, state, force, actor, critic, wall_loss = self.losses.tolist()
        base, track, outside, stuck, peak, roll, collision, effort, slip, wall_force, wall_cost = self.task.tolist()
        count = int(success + failure + timeout)
        self.total_episodes += count
        self.total_successes += int(success)
        transitions = history.total - self.last_transitions
        now = time.monotonic()
        seconds = now - self.round_started
        report = dict(
            **context,
            base_falls=int(base),
            track_falls=int(track),
            outside=int(outside),
            stuck=int(stuck),
            mean_peak_progress=mean_or_none(peak, count),
            roll_cost=mean_or_none(roll, transitions),
            collision_cost=mean_or_none(collision, transitions),
            effort_cost=mean_or_none(effort, transitions),
            slip_cost=mean_or_none(slip, transitions),
            wall_force_mean_n=mean_or_none(wall_force, transitions),
            wall_force_peak_n=float(self.wall_peak),
            wall_force_cost=mean_or_none(wall_cost, transitions),
            wall_force_loss=mean_or_none(wall_loss, self.wall_updates),
            episodes=count,
            successes=int(success),
            failures=int(failure),
            timeouts=int(timeout),
            total_episodes=self.total_episodes,
            total_successes=self.total_successes,
            episode_reward=mean_or_none(returns, count),
            episode_steps=mean_or_none(lengths, count),
            step_reward=mean_or_none(rewards, transitions),
            world_loss=mean_or_none(world, self.world_updates),
            state_loss=mean_or_none(state, self.world_updates),
            force_loss=mean_or_none(force, self.world_updates),
            actor_loss=mean_or_none(actor, self.actor_updates),
            imagined_return=mean_or_none(-actor, self.actor_updates),
            critic_loss=mean_or_none(critic, self.critic_updates),
            world_updates=self.world_updates,
            actor_updates=self.actor_updates,
            critic_updates=self.critic_updates,
            replay_size=sum(span.stop - span.start for span in history.spans),
            replay_capacity=history.capacity,
            replay_maps=len(history.spans),
            transitions=history.total,
            round_transitions=transitions,
            throughput=transitions / max(seconds, 1e-9),
            elapsed=now - self.started,
            round_seconds=seconds,
        )
        self.outcomes.zero_()
        self.task.zero_()
        self.wall_peak.zero_()
        self.wall_updates = 0
        self.losses.zero_()
        self.world_updates = self.actor_updates = self.critic_updates = 0
        self.last_transitions = history.total
        self.round_started = now
        return format_round_report(report)
