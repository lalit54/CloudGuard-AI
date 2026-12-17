
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path


st.set_page_config(
    page_title="Reinforcement Learning | CloudGuard AI",
    page_icon="🤖",
    layout="wide",
)


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "data" / "processed" / "notebook_10"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"


def load_csv(filename):
    """Load a Notebook 10 CSV artifact safely."""
    path = RESULTS_DIR / filename

    if not path.exists():
        st.warning(f"Artifact not found: {path}")
        return None

    try:
        return pd.read_csv(path)
    except Exception as error:
        st.error(f"Could not read {filename}: {error}")
        return None


def show_figure(filename, caption=None):
    """Display a saved Notebook 10 figure if available."""
    path = FIGURES_DIR / filename

    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.warning(f"Figure not found: {filename}")


def find_column(dataframe, candidates):
    """Find a column using case-insensitive name matching."""
    lookup = {
        column.lower().replace(" ", "_"): column
        for column in dataframe.columns
    }

    for candidate in candidates:
        key = candidate.lower().replace(" ", "_")
        if key in lookup:
            return lookup[key]

    return None


# Page heading
st.title("🤖 Reinforcement Learning")
st.subheader("Simulated Cloud Resource Management")

st.markdown(
    """
    This module demonstrates a tabular Q-learning agent interacting
    with a custom simulated cloud-server environment.

    The agent learns a policy by exploring resource-management actions
    and receiving rewards defined by the simulator.
    """
)

st.divider()


# 1. Simulation environment
st.header("1. Simulation Environment")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Training Episodes", "1,000")

with col2:
    st.metric("Q-Table States", "729")

with col3:
    st.metric("Available Actions", "3")

st.write("**State features:**")

st.write(
    "CPU usage, RAM usage, disk usage, network traffic, "
    "temperature, and active jobs."
)

st.write("**Available actions:**")

st.markdown(
    """
    - **No Action:** Maintain the current simulated state.
    - **Scale Resources:** Apply a simulated resource-scaling action.
    - **Redistribute Workload:** Apply a simulated workload redistribution.
    """
)

st.caption(
    "The environment uses discretized states and simplified simulated "
    "transitions. It does not use verified real-world server failure events."
)

st.divider()


# 2. Training behavior
st.header("2. Q-Learning Training")

st.write(
    "The following figures were generated during the Notebook 10 "
    "training process."
)

col1, col2 = st.columns(2)

with col1:
    show_figure(
        "10_q_learning_training_rewards.png",
        "Q-learning training rewards",
    )

with col2:
    show_figure(
        "10_epsilon_decay.png",
        "Exploration rate (epsilon) decay",
    )

training_history = load_csv("training_history.csv")

if training_history is not None:
    with st.expander("View training history data"):
        st.dataframe(
            training_history,
            use_container_width=True,
            hide_index=True,
        )

st.divider()


# 3. Policy evaluation
st.header("3. Policy Performance Comparison")

policy_df = load_csv("policy_evaluation_summary.csv")

if policy_df is not None:
    policy_col = find_column(policy_df, ["Policy"])
    reward_col = find_column(
        policy_df,
        ["Mean_Reward", "Mean Reward", "Average_Reward", "Reward_Mean"],
    )
    std_col = find_column(
        policy_df,
        [
            "Std_Reward",
            "Reward_Std",
            "Reward_Standard_Deviation",
            "Reward Standard Deviation",
        ],
    )

    if policy_col and reward_col:
        display_df = policy_df.copy()

        rename_columns = {
            policy_col: "Policy",
            reward_col: "Mean Reward",
        }

        if std_col:
            rename_columns[std_col] = "Reward Standard Deviation"

        display_df = display_df.rename(columns=rename_columns)

        st.write(
            "Each policy was evaluated over 100 simulated episodes. "
            "A higher reward (or a less negative reward) is better."
        )

        st.dataframe(
            display_df.style.format(
                {
                    column: "{:.4f}"
                    for column in display_df.select_dtypes(
                        include="number"
                    ).columns
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

        best_policy = display_df.loc[
            display_df["Mean Reward"].idxmax()
        ]

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Best Evaluated Policy",
                str(best_policy["Policy"]),
            )

        with col2:
            st.metric(
                "Best Mean Reward",
                f"{best_policy['Mean Reward']:.4f}",
            )

        fig_rewards = px.bar(
            display_df.sort_values(
                "Mean Reward",
                ascending=False,
            ),
            x="Policy",
            y="Mean Reward",
            title="Mean Simulated Reward by Policy",
            text_auto=".4f",
            color="Policy",
        )

        fig_rewards.update_layout(showlegend=False)

        st.plotly_chart(
            fig_rewards,
            use_container_width=True,
        )

    else:
        st.warning(
            "Could not identify the policy and mean reward columns. "
            "The original evaluation data is shown below."
        )
        st.dataframe(policy_df, use_container_width=True)

st.divider()


# 4. Policy action behavior
st.header("4. Policy Action Distribution")

action_df = load_csv("policy_action_counts.csv")

if action_df is not None:
    st.write(
        "The table and chart below show how frequently each policy "
        "selected each available action during evaluation."
    )

    st.dataframe(
        action_df,
        use_container_width=True,
        hide_index=True,
    )

    policy_col = find_column(action_df, ["Policy"])
    action_col = find_column(action_df, ["Action"])
    count_col = find_column(
        action_df,
        ["Count", "Action_Count", "Frequency", "Total"],
    )

    if policy_col and action_col and count_col:
        fig_actions = px.bar(
            action_df,
            x=policy_col,
            y=count_col,
            color=action_col,
            barmode="group",
            title="Action Counts by Evaluation Policy",
            labels={
                policy_col: "Policy",
                count_col: "Number of Actions",
                action_col: "Action",
            },
        )

        st.plotly_chart(
            fig_actions,
            use_container_width=True,
        )

show_figure(
    "10_policy_action_frequencies.png",
    "Policy action frequencies",
)

st.divider()


# 5. Learned Q-table behavior
st.header("5. Learned Q-Table and Preferred Actions")

q_table_df = load_csv("q_table_action_summary.csv")

if q_table_df is not None:
    with st.expander("View Q-table action summary"):
        st.dataframe(
            q_table_df,
            use_container_width=True,
            hide_index=True,
        )

show_figure(
    "10_preferred_actions_by_state.png",
    "Preferred actions across discretized states",
)

st.divider()


# 6. Simulated resource trajectories
st.header("6. Resource Management Trajectories")

st.write(
    "These plots illustrate how resource conditions changed inside "
    "the simulated environment during representative evaluation episodes."
)

col1, col2 = st.columns(2)

with col1:
    show_figure(
        "10_cpu_trajectories.png",
        "Simulated CPU trajectories",
    )

with col2:
    show_figure(
        "10_ram_trajectories.png",
        "Simulated RAM trajectories",
    )

show_figure(
    "10_temperature_trajectories.png",
    "Simulated temperature trajectories",
)

trajectory_df = load_csv("representative_trajectories.csv")

if trajectory_df is not None:
    with st.expander("View representative trajectory data"):
        st.dataframe(
            trajectory_df,
            use_container_width=True,
            hide_index=True,
        )

st.divider()


# 7. Key findings
st.header("7. Key Findings")

st.markdown(
    """
    - The trained agent uses tabular Q-learning with 729 discretized states.
    - Three actions are available: No Action, Scale Resources, and
      Redistribute Workload.
    - The trained Q-learning policy achieved a slightly higher mean
      simulated reward than the random policy.
    - The trained policy selected No Action frequently during evaluation,
      indicating conservative behavior under the simulator's reward
      and transition assumptions.
    """
)

st.warning(
    """
    **Research limitation:** These results come from a custom synthetic
    simulator. The environment uses simplified state transitions and
    reward assumptions. The results do not establish real-world cloud
    optimization, verified server-failure prediction, failure prevention,
    or production effectiveness.
    """
)

st.caption(
    "CloudGuard AI | Simulated Reinforcement Learning Module"
)
