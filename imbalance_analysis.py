import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

df = pd.read_csv(
    "datasets/cleaned_bank_data.csv"
)

Path("results").mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")


def save_chart(name):
    plt.tight_layout()
    plt.savefig(f"results/{name}.png", dpi=200)
    plt.close()


# 1. Class distribution
counts = df["Subscribed"].value_counts().sort_index()

counts.index = ["Not Subscribed", "Subscribed"]

plt.figure(figsize=(9, 5))

ax = counts.plot(
    kind="bar",
    color=["#2563EB", "#F59E0B"]
)

ax.bar_label(ax.containers[0], padding=3)

plt.title("Original Class Distribution")
plt.ylabel("Number of Records")
plt.xticks(rotation=0)

save_chart("class_distribution")


# 2. Imbalance percentage
plt.figure(figsize=(7, 7))

counts.plot(
    kind="pie",
    autopct="%1.2f%%",
    colors=["#2563EB", "#F59E0B"],
    wedgeprops={"width": 0.45}
)

plt.title("Customer Subscription Percentage")
plt.ylabel("")

save_chart("imbalance_percentage")


# 3. Subscription rate by job
job_rates = (
    df.groupby("job")["Subscribed"]
    .mean() * 100
).sort_values()

plt.figure(figsize=(10, 7))

job_rates.plot(
    kind="barh",
    color="teal"
)

plt.title("Subscription Rate by Occupation")
plt.xlabel("Subscription Rate (%)")

save_chart("job_subscription_rate")


# 4. Previous campaign outcome
previous_outcome = (
    df.groupby("poutcome")["Subscribed"]
    .mean() * 100
).sort_values()

plt.figure(figsize=(9, 5))

previous_outcome.plot(
    kind="barh",
    color="purple"
)

plt.title("Subscription Rate by Previous Campaign Outcome")
plt.xlabel("Subscription Rate (%)")

save_chart("previous_campaign_outcome")


# 5. Subscription rate by contact method
contact_rates = (
    df.groupby("contact")["Subscribed"]
    .mean() * 100
).sort_values()

plt.figure(figsize=(9, 5))

contact_rates.plot(
    kind="barh",
    color="green"
)

plt.title("Subscription Rate by Contact Method")
plt.xlabel("Subscription Rate (%)")

save_chart("contact_subscription_rate")


# Save summary reports
counts.to_csv(
    "results/class_distribution.csv"
)

job_rates.to_csv(
    "results/job_subscription_rate.csv"
)

previous_outcome.to_csv(
    "results/previous_campaign_outcome.csv"
)

contact_rates.to_csv(
    "results/contact_subscription_rate.csv"
)


print("Class Distribution:")
print(counts)

print("\nImbalance Ratio:",
      round(counts.max() / counts.min(), 2))

print("\nMajority-Class Accuracy:",
      round(counts.max() / counts.sum() * 100, 2),
      "%")

print("\nSubscription Rate by Occupation:")
print(job_rates.round(2))

print("\nPrevious Campaign Outcome:")
print(previous_outcome.round(2))

print("\nContact Method Subscription Rate:")
print(contact_rates.round(2))

print("\nClass imbalance analysis completed!")
print("5 graphs and 4 summary CSV files saved.")