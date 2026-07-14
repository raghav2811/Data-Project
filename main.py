from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def load_and_prepare_data(csv_path: Path) -> pd.DataFrame:
	df = None
	for encoding in ["utf-8", "latin1", "cp1252"]:
		try:
			df = pd.read_csv(csv_path, encoding=encoding)
			break
		except UnicodeDecodeError:
			continue

	if df is None:
		raise UnicodeDecodeError("unknown", b"", 0, 1, "Could not decode CSV with tried encodings")

	# Parse date columns and derive useful temporal features.
	df["Order Date"] = pd.to_datetime(df["Order Date"])
	df["Ship Date"] = pd.to_datetime(df["Ship Date"])
	df["Shipping Days"] = (df["Ship Date"] - df["Order Date"]).dt.days
	df["Order Year"] = df["Order Date"].dt.year
	df["Order Month"] = df["Order Date"].dt.month

	return df


def run_eda(df: pd.DataFrame, output_dir: Path) -> None:
	output_dir.mkdir(exist_ok=True)
	sns.set_theme(style="whitegrid")

	sales_by_category = (
		df.groupby("Category", as_index=False)["Sales"].sum().sort_values("Sales", ascending=False)
	)
	profit_by_category = (
		df.groupby("Category", as_index=False)["Profit"].sum().sort_values("Profit", ascending=False)
	)
	discount_profit = (
		df.groupby("Discount", as_index=False)["Profit"].mean().sort_values("Discount")
	)
	monthly_sales = (
		df.groupby(df["Order Date"].dt.to_period("M"))["Sales"].sum().reset_index()
	)
	monthly_sales["Order Date"] = monthly_sales["Order Date"].dt.to_timestamp()

	plt.figure(figsize=(9, 5))
	sns.barplot(data=sales_by_category, x="Category", y="Sales", hue="Category", palette="Blues_d", legend=False)
	plt.title("Total Sales by Category")
	plt.xticks(rotation=15)
	plt.tight_layout()
	plt.savefig(output_dir / "sales_by_category.png", dpi=150)
	plt.close()

	plt.figure(figsize=(10, 5))
	sns.barplot(data=profit_by_category, x="Category", y="Profit", hue="Category", palette="Greens_d", legend=False)
	plt.title("Total Profit by Category")
	plt.xticks(rotation=15)
	plt.tight_layout()
	plt.savefig(output_dir / "profit_by_category.png", dpi=150)
	plt.close()

	plt.figure(figsize=(10, 5))
	sns.lineplot(data=discount_profit, x="Discount", y="Profit", marker="o")
	plt.title("Average Profit vs Discount")
	plt.tight_layout()
	plt.savefig(output_dir / "profit_vs_discount.png", dpi=150)
	plt.close()

	plt.figure(figsize=(11, 5))
	sns.lineplot(data=monthly_sales, x="Order Date", y="Sales", marker="o")
	plt.title("Monthly Sales Trend")
	plt.tight_layout()
	plt.savefig(output_dir / "monthly_sales_trend.png", dpi=150)
	plt.close()

	top_states = (
		df.groupby("State", as_index=False)["Profit"].sum().sort_values("Profit", ascending=False).head(10)
	)
	plt.figure(figsize=(10, 6))
	sns.barplot(data=top_states, x="Profit", y="State", hue="State", palette="viridis", legend=False)
	plt.title("Top 10 States by Total Profit")
	plt.tight_layout()
	plt.savefig(output_dir / "top_states_by_profit.png", dpi=150)
	plt.close()


def train_prediction_model(df: pd.DataFrame) -> dict:
	feature_cols = [
		"Sales",
		"Quantity",
		"Discount",
		"Shipping Days",
		"Order Month",
		"Category",
		"Sub-Category",
		"Segment",
		"Region",
		"Ship Mode",
		"State",
	]

	X = df[feature_cols]
	y = df["Profit"]

	categorical_features = [
		"Category",
		"Sub-Category",
		"Segment",
		"Region",
		"Ship Mode",
		"State",
	]
	numeric_features = ["Sales", "Quantity", "Discount", "Shipping Days", "Order Month"]

	preprocessor = ColumnTransformer(
		transformers=[
			("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
			("num", "passthrough", numeric_features),
		]
	)

	model = Pipeline(
		steps=[
			("preprocessor", preprocessor),
			(
				"regressor",
				RandomForestRegressor(
					n_estimators=300,
					random_state=42,
					n_jobs=-1,
				),
			),
		]
	)

	X_train, X_test, y_train, y_test = train_test_split(
		X,
		y,
		test_size=0.2,
		random_state=42,
	)

	model.fit(X_train, y_train)
	preds = model.predict(X_test)

	return {
		"mae": mean_absolute_error(y_test, preds),
		"rmse": mean_squared_error(y_test, preds) ** 0.5,
		"r2": r2_score(y_test, preds),
		"test_count": len(y_test),
	}


def print_business_findings(df: pd.DataFrame, metrics: dict, output_dir: Path) -> None:
	total_sales = df["Sales"].sum()
	total_profit = df["Profit"].sum()
	profit_margin = (total_profit / total_sales) * 100

	category_profit = df.groupby("Category")["Profit"].sum().sort_values(ascending=False)
	worst_subcategories = (
		df.groupby("Sub-Category")["Profit"].sum().sort_values().head(5)
	)
	best_region = df.groupby("Region")["Profit"].sum().idxmax()

	print("\n=== Retail Analytics Project: Sample Superstore ===")
	print(f"Records analyzed: {len(df):,}")
	print(f"Total Sales: ${total_sales:,.2f}")
	print(f"Total Profit: ${total_profit:,.2f}")
	print(f"Overall Profit Margin: {profit_margin:.2f}%")

	print("\nTop Categories by Profit:")
	for cat, val in category_profit.items():
		print(f"- {cat}: ${val:,.2f}")

	print("\nBottom 5 Sub-Categories by Profit (Loss Drivers):")
	for sub, val in worst_subcategories.items():
		print(f"- {sub}: ${val:,.2f}")

	print(f"\nMost profitable region: {best_region}")

	print("\n=== Prediction Model (Profit Estimation) ===")
	print(f"Test set size: {metrics['test_count']}")
	print(f"MAE: {metrics['mae']:.2f}")
	print(f"RMSE: {metrics['rmse']:.2f}")
	print(f"R^2: {metrics['r2']:.3f}")

	print("\nSaved Visualizations:")
	for image in sorted(output_dir.glob("*.png")):
		print(f"- {image.name}")

	print("\nConclusions:")
	print("1. Discounting strategy is strongly linked to profitability and should be optimized by category.")
	print("2. A few sub-categories create most losses; targeted pricing and product-mix changes can improve margin.")
	print("3. The trained model provides a practical baseline for predicting order-level profit and flagging risky orders.")


def main() -> None:
	csv_path = Path(__file__).with_name("SampleSuperstore.csv")
	output_dir = Path(__file__).with_name("outputs")

	if not csv_path.exists():
		raise FileNotFoundError(f"Dataset not found at: {csv_path}")

	df = load_and_prepare_data(csv_path)
	run_eda(df, output_dir)
	metrics = train_prediction_model(df)
	print_business_findings(df, metrics, output_dir)


if __name__ == "__main__":
	main()
