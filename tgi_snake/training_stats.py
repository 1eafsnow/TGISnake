"""Training statistics for one completed environment-map round."""
import time
from .timing import DT


def mean_or_none(total, count):
    return total / count if count else None


def format_mean(value):
    return "N/A" if value is None else f"{value:.6f}"


def format_round_report(report):
    count = report["episodes"]
    successes = report["successes"]
    total = report["total_episodes"]
    total_successes = report["total_successes"]
    return "\n".join([
        f"========== MAP ROUND {report['round_index']} | iteration={report['iteration']}/{report['iterations']} "
        f"| phase={report['phase']} | seed={report['map_seed']} | yaw={report.get('spawn_yaw_deg', 180):.1f}° ==========",
        f"Task: success={successes}/{count} ({100 * successes / max(1, count):.2f}%) "
        f"| failure={report['failures']} | timeout={report['timeouts']} "
        f"| total_success={total_successes}/{total} ({100 * total_successes / max(1, total):.2f}%)",
        f"Progress: mean_peak_progress={format_mean(report.get('mean_peak_progress'))} "
        f"| mean_peak_distance_m={format_mean(report.get('mean_peak_distance_m'))} "
        f"| mean_travel_m={format_mean(report.get('mean_travel_m'))} "
        f"| mean_final_goal_distance_m={format_mean(report.get('mean_final_goal_distance_m'))}",
        f"Reward: step_mean={format_mean(report['step_reward'])} "
        f"| episode_mean={format_mean(report['episode_reward'])}",
        f"Motion: mean_speed_mps={format_mean(report.get('mean_speed_mps'))} "
        f"| track_roll_cost={format_mean(report.get('track_roll_cost'))} "
        f"| steering_cost={format_mean(report.get('steering_posture'))} "
        f"| mean_abs_pitch_deg={format_mean(report.get('mean_abs_pitch_deg'))} "
        f"| contact_timeout={report.get('contact_timeouts', 0)} "
        f"| round_seconds={report['round_seconds']:.1f}",
        "================================================",
    ])


class TrainingStats:
    def __init__(self, num_envs, device):
        import torch

        self.torch = torch
        self.episode_returns = torch.zeros(num_envs, device=device)
        # Successes, failures, timeouts, return sum, length sum, step reward sum.
        self.outcomes = torch.zeros(6, device=device)
        self.task = torch.zeros(26, device=device)
        self.travel = torch.zeros(num_envs, device=device)
        self.distance_totals = torch.zeros(4, device=device)
        self.max_contact_steps = torch.zeros((), device=device)
        self.base_contact_seen = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.track_contact_seen = torch.zeros_like(self.base_contact_seen)
        self.peak_progress = torch.zeros(num_envs, device=device)
        # World total, state MSE, force MSE, actor loss, critic loss.
        self.losses = torch.zeros(6, device=device)
        self.world_updates = 0
        self.actor_updates = 0
        self.critic_updates = 0
        self.total_episodes = 0
        self.total_successes = 0
        self.last_transitions = 0
        self.started = time.monotonic()
        self.round_started = self.started

    def record_step(self, rewards, active, terminal, done, success, steps,
                    result=None, goal_station=None, progress_start=1.15,
                    travel_delta=None, goal_distance=None, abs_pitch_deg=None):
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
        if travel_delta is not None and goal_distance is not None:
            self.travel += torch.where(active, travel_delta, 0.0)
            self.distance_totals[:3] += torch.stack((
                torch.where(completed, self.travel, 0.0).sum(),
                torch.where(completed, goal_distance, 0.0).sum(),
                completed.sum(),
            ))
            self.travel.masked_fill_(completed, 0.0)
        if abs_pitch_deg is not None:
            self.distance_totals[3] += torch.where(active, abs_pitch_deg, 0.0).sum()
        if result is not None:
            progress = ((result.progress - progress_start) / (goal_station - progress_start)).clamp(0, 1)
            self.peak_progress = torch.maximum(self.peak_progress, torch.where(active, progress, 0.0))
            self.base_contact_seen |= active & result.base_fall
            self.track_contact_seen |= active & result.track_fall
            base = completed & self.base_contact_seen
            track = completed & self.track_contact_seen
            outside = completed & result.outside
            self.max_contact_steps = torch.maximum(
                self.max_contact_steps, torch.where(active, result.contact_age, 0).amax().float()
            )
            self.task += torch.stack((
                base.sum(), track.sum(), outside.sum(), (completed & result.contact_timeout).sum(),
                (completed & result.unsafe & ~result.outside & ~result.contact_timeout).sum(),
                torch.where(completed, self.peak_progress, 0.0).sum(),
                torch.where(completed, self.peak_progress * (goal_station - progress_start), 0.0).sum(),
                (completed & success & (self.base_contact_seen | self.track_contact_seen)).sum(),
                (active & (result.base_fall | result.track_fall)).sum(),
                torch.where(active, result.pos_score, 0.0).sum(),
                torch.where(active, result.heading_score, 0.0).sum(),
                torch.where(active, result.face_score, 0.0).sum(),
                torch.where(active, result.move_score, 0.0).sum(),
                torch.where(active, result.stand_score, 0.0).sum(),
                torch.where(active, result.speed_mps, 0.0).sum(),
                (active & result.inside_goal).sum(),
                torch.where(active, result.roll_cost, 0.0).sum(),
                torch.where(active, result.lateral_cost, 0.0).sum(),
                torch.where(active, result.action_rate, 0.0).sum(),
                torch.where(active, result.power, 0.0).sum(),
                torch.where(active, result.joint_velocity_cost, 0.0).sum(),
                torch.where(active, result.impact, 0.0).sum(),
                torch.where(active, result.joint_limit, 0.0).sum(),
                torch.where(active, result.pitch_posture, 0.0).sum(),
                torch.where(active, result.track_roll_cost, 0.0).sum(),
                torch.where(active, result.steering_posture, 0.0).sum(),
            ))
            self.peak_progress.masked_fill_(completed, 0.0)
            self.base_contact_seen.masked_fill_(completed, False)
            self.track_contact_seen.masked_fill_(completed, False)

    def record_world(self, loss, state_loss, force_loss, ground_loss=None):
        self.losses[:3] += self.torch.stack((
            loss.detach(), state_loss.detach(), force_loss.detach(),
        ))
        if ground_loss is not None:
            self.losses[5] += ground_loss.detach()
        self.world_updates += 1
    def record_actor(self, loss):
        self.losses[3] += loss.detach()
        self.actor_updates += 1

    def record_critic(self, loss):
        self.losses[4] += loss.detach()
        self.critic_updates += 1

    def finish_round(self, history, **context):
        # Only transfer training statistics to the CPU at the round boundary.
        success, failure, timeout, returns, lengths, rewards = self.outcomes.tolist()
        world, state, force, actor, critic, ground_loss = self.losses.tolist()
        (base, track, outside, contact_timeouts, unsafe_height, peak, peak_m,
         recovered, contact_steps, pos, heading, face, move, stand, speed,
         goal_steps, roll, lateral, action_rate, power, joint_velocity,
         impact, joint_limit, pitch_posture, track_roll, steering) = self.task.tolist()
        travel, final_distance, distance_count, pitch_deg = self.distance_totals.tolist()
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
            contact_timeouts=int(contact_timeouts),
            unsafe_height=int(unsafe_height),
            mean_peak_progress=mean_or_none(peak, count),
            mean_peak_distance_m=mean_or_none(peak_m, count),
            mean_travel_m=mean_or_none(travel, distance_count),
            mean_final_goal_distance_m=mean_or_none(final_distance, distance_count),
            mean_abs_pitch_deg=mean_or_none(pitch_deg, transitions),
            success_after_contact=int(recovered),
            contact_step_fraction=mean_or_none(contact_steps, transitions),
            max_contact_seconds=float(self.max_contact_steps.item()) * DT,
            pos_score=mean_or_none(pos, transitions),
            heading_score=mean_or_none(heading, transitions),
            face_score=mean_or_none(face, transitions),
            move_score=mean_or_none(move, transitions),
            stand_score=mean_or_none(stand, transitions),
            mean_speed_mps=mean_or_none(speed, transitions),
            goal_step_fraction=mean_or_none(goal_steps, transitions),
            roll_cost=mean_or_none(roll, transitions),
            lateral_cost=mean_or_none(lateral, transitions),
            action_rate=mean_or_none(action_rate, transitions),
            power_w=mean_or_none(power, transitions),
            joint_velocity_cost=mean_or_none(joint_velocity, transitions),
            impact=mean_or_none(impact, transitions),
            joint_limit=mean_or_none(joint_limit, transitions),
            pitch_posture=mean_or_none(pitch_posture, transitions),
            track_roll_cost=mean_or_none(track_roll, transitions),
            steering_posture=mean_or_none(steering, transitions),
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
            ground_loss=mean_or_none(ground_loss, self.world_updates),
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
        self.distance_totals.zero_()
        self.max_contact_steps.zero_()
        self.losses.zero_()
        self.world_updates = self.actor_updates = self.critic_updates = 0
        self.last_transitions = history.total
        self.round_started = now
        return format_round_report(report)
