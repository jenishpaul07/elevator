import streamlit as st
import numpy as np
import random

st.title("🏢 Smart Elevator System using Q-Learning")

st.write("This simulation shows how an elevator learns optimal movements using Reinforcement Learning.")

# States (Elevator positions)
states = ["Lower Floor", "Middle Floor", "Upper Floor"]

# Actions
actions = ["Move Up", "Move Down", "Stay"]

# Q Table
Q = np.zeros((3,3))

# Parameters
alpha = st.slider("Learning Rate (alpha)",0.1,1.0,0.7)
gamma = st.slider("Discount Factor (gamma)",0.1,1.0,0.9)
episodes = st.slider("Training Episodes",100,2000,500)

# Environment function
def environment(state, action):

    # move up
    if action == 0 and state < 2:
        return state + 1, 5

    # move down
    if action == 1 and state > 0:
        return state - 1, 5

    # stay
    if action == 2:
        return state, 2

    return state, -5


if st.button("Train Elevator System"):

    for ep in range(episodes):

        state = random.randint(0,2)

        for step in range(10):

            action = random.randint(0,2)

            next_state, reward = environment(state, action)

            best_next = np.max(Q[next_state])

            Q[state,action] = Q[state,action] + alpha * (
                reward + gamma * best_next - Q[state,action]
            )

            state = next_state

    st.success("Training Completed!")

    st.subheader("Learned Q Table")
    st.write(Q)

    st.subheader("Best Action for Each State")

    for i in range(len(states)):
        best_action = actions[np.argmax(Q[i])]
        st.write(states[i] + " → " + best_action)