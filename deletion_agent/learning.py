"""Trajectory sampling and episode-level policy-gradient updates."""
import numpy as np
import tensorflow as tf

from .policy import action_terms, choose_action, policy_inputs


def rollout(game, policy, mean, std, rng=None, stop_threshold=.5):
    memory = tf.zeros(policy.hidden_units)
    decisions = []
    while not game.done:
        if not game.can_delete:
            game.stop()  # Forced termination has no trainable decision.
            break
        observation = game.observe()
        output = policy(policy_inputs(observation, mean, std, memory), training=False)
        action = choose_action(policy, output, len(game.features), game.config, rng, stop_threshold)
        reward = game.stop() if action is None else game.delete(*action)
        decisions.append(dict(observation=observation, action=action, reward=reward))
        memory = output['memory']
    return decisions


def discounted_returns(decisions, gamma):
    value, returns = 0., []
    for decision in reversed(decisions):
        if decision['reward'] is None:
            raise ValueError('Learning requires training labels; inference trajectories have no reward')
        value = decision['reward']+gamma*value
        returns.append(value)
    return np.asarray(returns[::-1], dtype=np.float32)


def update_episode(policy, optimizer, decisions, mean, std, config,
                   gamma=1., value_weight=.5, entropy_weight=.01, gradient_clip=1.):
    if not decisions:
        return dict(actor_loss=0., critic_loss=0., entropy=0., total_loss=0.)
    returns = tf.convert_to_tensor(discounted_returns(decisions, gamma))
    # Replay the sampled history under one tape. Oracle outputs and labels remain
    # fixed data; gradients flow through action probabilities and recurrent memory.
    with tf.GradientTape() as tape:
        memory = tf.zeros(policy.hidden_units)
        actor, critic, entropies = [], [], []
        for index, decision in enumerate(decisions):
            observation = decision['observation']
            output = policy(policy_inputs(observation, mean, std, memory), training=False)
            log_probability, entropy = action_terms(policy, output, decision['action'],
                                                    len(observation['features']), config)
            advantage = returns[index]-output['value']
            actor.append(-(gamma**index)*tf.stop_gradient(advantage)*log_probability)
            critic.append(tf.square(advantage))
            entropies.append(entropy)
            memory = output['memory']
        actor_loss = tf.reduce_sum(actor)
        critic_loss = tf.reduce_mean(critic)
        entropy = tf.reduce_sum(entropies)
        total = actor_loss+value_weight*critic_loss-entropy_weight*entropy
    pairs = [(g, v) for g, v in zip(tape.gradient(total, policy.trainable_variables),
                                    policy.trainable_variables) if g is not None]
    gradients, variables = zip(*pairs)
    gradients, _ = tf.clip_by_global_norm(gradients, gradient_clip)
    optimizer.apply_gradients(zip(gradients, variables))
    return {name: float(value) for name, value in dict(actor_loss=actor_loss,
            critic_loss=critic_loss, entropy=entropy, total_loss=total).items()}
