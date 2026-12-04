import os
import time
from datetime import datetime
import argparse
import gymnasium as gym
import numpy as np
import torch
from ppo import PPO

from gym_pybullet_drones.utils.Logger import Logger
from gym_pybullet_drones.envs.HoverAviary import HoverAviary
from gym_pybullet_drones.envs.MultiHoverAviary import MultiHoverAviary
from gym_pybullet_drones.utils.utils import sync, str2bool
from gym_pybullet_drones.utils.enums import ObservationType, ActionType


def should_record_episode(episode_number, record_every):
    return episode_number % record_every == 0


# init environment
def train():
    parser = argparse.ArgumentParser(description='Train PPO hover in PyBullet.')
    gui_group = parser.add_mutually_exclusive_group()
    gui_group.add_argument('--gui', dest='gui', action='store_true', help='Open PyBullet GUI (default).')
    gui_group.add_argument('--no-gui', dest='gui', action='store_false', help='Run without PyBullet GUI.')
    parser.set_defaults(gui=True)
    parser.add_argument('--record-video', action='store_true', help='Record the simulation video.')
    parser.add_argument('--record-every', type=int, default=50, help='Record one episode every N episodes (default: 50).')
    parser.add_argument('--obs', choices=[item.value for item in ObservationType], default='kin')
    parser.add_argument('--act', choices=[item.value for item in ActionType], default='rpm')
    parser.add_argument('--max-timesteps', type=int, default=int(3e6))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--log-dir', default='log_dir')
    parser.add_argument('--run-num', default='hover_8')
    parser.add_argument('--action-std', type=float, default=0.6)
    parser.add_argument('--action-std-decay-rate', type=float, default=0.05)
    parser.add_argument('--min-action-std', type=float, default=0.1)
    parser.add_argument('--action-std-decay-freq', type=int, default=int(2.5e5))
    parser.add_argument('--k-epochs', type=int, default=80)
    parser.add_argument('--gamma', type=float, default=0.99)
    parser.add_argument('--eps-clip', type=float, default=0.2)
    parser.add_argument('--lr-actor', type=float, default=0.0003)
    parser.add_argument('--lr-critic', type=float, default=0.001)
    parser.add_argument('--update-episodes', type=int, default=4)
    parser.add_argument('--print-episodes', type=int, default=10)
    parser.add_argument('--log-episodes', type=int, default=2)
    parser.add_argument('--save-model-freq', type=int, default=int(1e5))
    args = parser.parse_args()
    if args.record_every <= 0:
        parser.error('--record-every must be positive.')
    if args.obs != ObservationType.KIN.value or args.act != ActionType.RPM.value:
        parser.error('train_hover.py hiện chỉ hỗ trợ --obs kin và --act rpm.')

    default_obs = ObservationType(args.obs)
    default_act = ActionType(args.act)

    env = HoverAviary(
        gui=args.gui,
        record=False,
        obs=default_obs,
        act=default_act,
    )
    # init agent
    state_dim = 12
    action_dim = 4
    action_std = args.action_std
    action_std_decay_rate = args.action_std_decay_rate
    min_action_std = args.min_action_std
    action_std_decay_freq = args.action_std_decay_freq
    #####################################################

    ################ PPO hyperparameters ################
    #update_timestep = max_ep_len * 4      # update policy every n timesteps
    max_training_timesteps = args.max_timesteps
    K_epochs = args.k_epochs
    eps_clip = args.eps_clip
    gamma = args.gamma
    lr_actor = args.lr_actor
    lr_critic = args.lr_critic

    log_dir = os.path.abspath(args.log_dir)
    run_num = args.run_num
    run_dir = os.path.join(log_dir, str(run_num))
    log_f_name = os.path.join(log_dir, 'PPO_log_' + str(run_num) + ".csv")
    os.makedirs(run_dir, exist_ok=True)
    checkpoint_path = os.path.join(log_dir, "ppo_drone.pth")

    print("current logging run number for " + " gym pybulet drone : ", run_num)
    print("logging at : " + log_f_name)
    log_f = open(log_f_name,"w+")
    log_f.write('episode,timestep,reward\n')
    # log avg reward in the interval (in num timesteps)
    print(env.EPISODE_LEN_SEC)
    print(env.CTRL_FREQ)
    print("step per episode", env.EPISODE_LEN_SEC*env.CTRL_FREQ)
    update_timestep = env.EPISODE_LEN_SEC * env.CTRL_FREQ * args.update_episodes
    print_freq = env.EPISODE_LEN_SEC * env.CTRL_FREQ * args.print_episodes
    log_freq = env.EPISODE_LEN_SEC * env.CTRL_FREQ * args.log_episodes
    save_model_freq = args.save_model_freq
    # printing and logging variables
    print_running_reward = 0
    print_running_episodes = 0

    log_running_reward = 0
    log_running_episodes = 0

    ppo_agent = PPO(state_dim, action_dim, lr_actor, lr_critic, gamma, K_epochs, eps_clip, action_std)

    start_time = datetime.now().replace(microsecond=0)
    print("Started training at (GMT) : ", start_time)

    time_step = 0
    i_episode = 0
    while time_step <= max_training_timesteps:
        env.RECORD = args.record_video and should_record_episode(
            i_episode + 1, args.record_every
        )
        if env.RECORD:
            print(f"Recording episode {i_episode + 1}")
        obs, info = env.reset(seed=args.seed, options={})

        current_ep_reward = 0
        for i in range((env.EPISODE_LEN_SEC)*env.CTRL_FREQ):
            action = ppo_agent.select_action(obs)
            #print(action)
            #print("action",action.shape)
            action = np.expand_dims(action, axis=0)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            #print("Obs:", obs, "\tAction", action, "\tReward:", reward, "\tTerminated:", terminated, "\tTruncated:", truncated)
             # saving reward and is_terminals
            ppo_agent.buffer.rewards.append(reward)
            ppo_agent.buffer.is_terminals.append(done)

            time_step += 1
            current_ep_reward += reward

            # update PPO agent
            if time_step % update_timestep == 0:
                ppo_agent.update()

            if time_step % action_std_decay_freq == 0:
                ppo_agent.decay_action_std(action_std_decay_rate, min_action_std)

            if time_step % log_freq == 0:

                # log average reward till last episode
                log_avg_reward = log_running_reward / log_running_episodes
                log_avg_reward = round(log_avg_reward, 4)

                log_f.write('{},{},{}\n'.format(i_episode, time_step, log_avg_reward))
                log_f.flush()

                log_running_reward = 0
                log_running_episodes = 0

            if time_step % print_freq == 0:

                    # print average reward till last episode
                    print_avg_reward = print_running_reward / print_running_episodes
                    print_avg_reward = round(print_avg_reward, 2)

                    print("Episode : {} \t\t Timestep : {} \t\t Average Reward : {}".format(i_episode, time_step, print_avg_reward))

                    print_running_reward = 0
                    print_running_episodes = 0


            # save model weights
            if time_step % save_model_freq == 0:
                print("--------------------------------------------------------------------------------------------")
                checkpoint_path = os.path.join(run_dir, str(i_episode) + "_ppo_drone.pth")
                print("saving model at : " + checkpoint_path)
                ppo_agent.save(checkpoint_path)
                print("model saved")
                print("Elapsed Time  : ", datetime.now().replace(microsecond=0) - start_time)
                print("--------------------------------------------------------------------------------------------")

            # break; if the episode is over
            if done:
                break


        print_running_reward += current_ep_reward
        print_running_episodes += 1

        log_running_reward += current_ep_reward
        log_running_episodes += 1

        i_episode += 1


    log_f.close()
    env.close()



    # print total training time
    print("============================================================================================")
    end_time = datetime.now().replace(microsecond=0)
    print("Started training at (GMT) : ", start_time)
    print("Finished training at (GMT) : ", end_time)
    print("Total training time  : ", end_time - start_time)
    print("============================================================================================")


if __name__ == '__main__':
    train()
