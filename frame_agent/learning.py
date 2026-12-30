"""Terminal-only Monte Carlo actor/critic learning, with full recurrent replay."""
import numpy as np
import tensorflow as tf
from .policy import policy_inputs, choose_action, action_terms


def rollout(episode, policy, mean, std, rng=None, stop_threshold=.5, on_transition=None):
    memory = tf.zeros(policy.hidden_units)
    decisions = []
    while not episode.done:
        observation = episode.observe()
        if not episode.can_remove:
            reward = episode.stop(reason='removal_limit_or_minimum_remainder')
            decisions.append(dict(observation=observation, action=None, reward=reward, trainable=False))
            if on_transition:
                on_transition(episode.trace[-1])
            break
        output = policy(policy_inputs(observation, mean, std, memory), training=False)
        action = choose_action(output, rng, stop_threshold)
        reward = episode.stop() if action is None else episode.remove(action)
        log_probability, entropy = action_terms(output, action)
        episode.trace[-1].update(stop_probability=float(tf.sigmoid(output['stop_logit'])),
            selected_frame_probability=(float(tf.nn.softmax(output['frame_logits'])[action])
                                        if action is not None else None),
            action_log_probability=float(log_probability), action_entropy=float(entropy),
            value_estimate=float(output['value']), memory_norm=float(tf.norm(output['memory'])))
        if on_transition:
            on_transition(episode.trace[-1])
        decisions.append(dict(observation=observation, action=action, reward=reward, trainable=True))
        memory = output['memory']
    return decisions


def returns_to_go(decisions):
    total, returns = 0., []
    for decision in reversed(decisions):
        if decision['reward'] is None:
            raise ValueError('Inference episodes have no reward and cannot be used for training')
        total += decision['reward']
        returns.append(total)
    return np.asarray(returns[::-1], dtype=np.float32)


def update_episode(policy, decisions, mean, std, value_weight=.5, entropy_weight=.01, gradient_clip=1.):
    if not any(d['trainable'] for d in decisions):
        return dict(actor_loss=0., critic_loss=0., entropy=0., total_loss=0.)
    returns = returns_to_go(decisions)
    with tf.GradientTape() as tape:
        memory = tf.zeros(policy.hidden_units)
        actors, critics, entropies = [], [], []
        for index, decision in enumerate(decisions):
            if not decision['trainable']:
                continue
            output = policy(policy_inputs(decision['observation'], mean, std, memory), training=False)
            log_probability, entropy = action_terms(output, decision['action'])
            advantage = returns[index]-output['value']
            actors.append(-tf.stop_gradient(advantage)*log_probability)
            critics.append(tf.square(advantage))
            entropies.append(entropy)
            memory = output['memory']
        actor, critic, entropy = tf.reduce_sum(actors), tf.reduce_mean(critics), tf.reduce_sum(entropies)
        loss = actor+value_weight*critic-entropy_weight*entropy
    pairs = [(g, v) for g, v in zip(tape.gradient(loss, policy.trainable_variables), policy.trainable_variables)
             if g is not None]
    gradients, variables = zip(*pairs)
    gradients, _ = tf.clip_by_global_norm(gradients, gradient_clip)
    policy.optimizer.apply_gradients(zip(gradients, variables))
    return {k: float(v) for k, v in dict(actor_loss=actor, critic_loss=critic, entropy=entropy, total_loss=loss).items()}
