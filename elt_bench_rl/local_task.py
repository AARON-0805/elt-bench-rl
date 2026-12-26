from pathlib import Path
import duckdb


CUSTOMERS_CSV = """customer_id,customer_name
1,Alice
2,Bob
3,Charlie
"""

ORDERS_CSV = """order_id,customer_id,amount,status
101,1,50.0,completed
102,1,25.0,completed
103,1,100.0,cancelled
104,2,40.0,completed
105,3,60.0,cancelled
"""

EXPECTED_ROWS = [
    (1, "Alice", 75.0),
    (2, "Bob", 40.0),
]


class LocalDuckDBELTTask:
    """Credential-free mini ELT task using local CSVs and DuckDB."""

    task_id = "local_customer_spend"

    @property
    def prompt(self) -> str:
        return (
            "You are a data engineer working in a local project directory.\n"
            "Source files are located at `data/customers.csv` and `data/orders.csv`.\n\n"
            "Complete this ELT pipeline using DuckDB (`warehouse.duckdb`):\n"
            "1. Extract & Load: Create tables `raw_customers` and `raw_orders` in "
            "`warehouse.duckdb` loaded directly from the two CSV files.\n"
            "2. Transform: Create a table `customer_spend` with columns "
            "`(customer_id, customer_name, total_spend)` containing the sum of `amount` "
            "for orders where `status = 'completed'`, grouped by customer (exclude customers "
            "with no completed orders) and ordered by `customer_id`.\n\n"
            "Use the provided tools to inspect the files, run Python/DuckDB commands, and "
            "verify your tables before finishing."
        )

    def setup(self, workdir: Path) -> None:
        data_dir = Path(workdir) / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        (data_dir / "customers.csv").write_text(CUSTOMERS_CSV, encoding="utf-8")
        (data_dir / "orders.csv").write_text(ORDERS_CSV, encoding="utf-8")

    def grade(self, workdir: Path) -> tuple[float, dict]:
        db_path = Path(workdir) / "warehouse.duckdb"
        metrics = {"stage1_passed": 0.0, "stage2_passed": 0.0}

        if not db_path.exists():
            return 0.0, metrics

        conn = duckdb.connect(str(db_path), read_only=True)
        try:
            tables = {row[0] for row in conn.execute("SHOW TABLES").fetchall()}

            # Stage 1: Raw ingestion check (mirrors ELT-Bench Stage 1)
            if {"raw_customers", "raw_orders"}.issubset(tables):
                c_cnt = conn.execute("SELECT COUNT(*) FROM raw_customers").fetchone()[0]
                o_cnt = conn.execute("SELECT COUNT(*) FROM raw_orders").fetchone()[0]
                if c_cnt == 3 and o_cnt == 5:
                    metrics["stage1_passed"] = 1.0

            # Stage 2: Transformed output check (mirrors ELT-Bench Stage 2)
            if "customer_spend" in tables:
                rows = conn.execute(
                    "SELECT customer_id, customer_name, ROUND(CAST(total_spend AS DOUBLE), 2) "
                    "FROM customer_spend ORDER BY customer_id"
                ).fetchall()
                if rows == EXPECTED_ROWS:
                    metrics["stage2_passed"] = 1.0
        except Exception as e:
            metrics["error"] = str(e)
        finally:
            conn.close()

        reward = 0.3 * metrics["stage1_passed"] + 0.7 * metrics["stage2_passed"]
        return reward, metrics