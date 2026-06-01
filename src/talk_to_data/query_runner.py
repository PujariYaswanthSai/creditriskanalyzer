"""Execute SQL queries against the project database."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Iterable

import pandas as pd
from dotenv import load_dotenv
from pandas.io.sql import DatabaseError

from src.talk_to_data.prompt_templates import SCHEMA_COLUMNS
from src.utils.logger import get_logger


class QueryRunner:
	"""Run SQL against the configured SQLite database and load applicant data."""

	def __init__(self, db_path: str | Path | None = None) -> None:
		load_dotenv()
		self.logger = get_logger(self.__class__.__name__)
		self.project_root = Path(__file__).resolve().parents[2]
		resolved_db_path = db_path or self._read_db_path_from_env()
		self.db_path = self._resolve_path(resolved_db_path)
		self.schema_path = self.project_root / "sql" / "schema.sql"

	def _read_db_path_from_env(self) -> str:
		from os import getenv

		db_path = getenv("DB_PATH")
		if not db_path:
			raise ValueError("DB_PATH is not set in the .env file")
		return db_path

	def _resolve_path(self, raw_path: str | Path) -> Path:
		path = Path(raw_path).expanduser()
		if not path.is_absolute():
			path = (self.project_root / path).resolve()
		path.parent.mkdir(parents=True, exist_ok=True)
		return path

	def _connect(self) -> sqlite3.Connection:
		return sqlite3.connect(self.db_path)

	def _ensure_schema(self, connection: sqlite3.Connection) -> None:
		if not self.schema_path.is_file():
			raise FileNotFoundError(f"Schema file not found at {self.schema_path}")

		schema_sql = self.schema_path.read_text(encoding="utf-8")
		connection.executescript(schema_sql)
		connection.commit()

	def run(self, sql: str) -> pd.DataFrame:
		"""Execute SQL and return the result set as a DataFrame."""

		try:
			with self._connect() as connection:
				self._ensure_schema(connection)
				return pd.read_sql_query(sql, connection)
		except Exception as exc:
			self.logger.exception("SQL execution failed")
			raise RuntimeError(f"Failed to execute SQL: {exc}") from exc

	def _align_to_schema(self, dataframe: pd.DataFrame) -> pd.DataFrame:
		aligned = dataframe.copy()
		for column in SCHEMA_COLUMNS:
			if column not in aligned.columns:
				aligned[column] = pd.NA
		return aligned[SCHEMA_COLUMNS]

	def load_data_to_db(self, dataframe: pd.DataFrame) -> None:
		"""Load a processed DataFrame into the applicants table."""

		aligned = self._align_to_schema(dataframe)

		try:
			with self._connect() as connection:
				self._ensure_schema(connection)
				connection.execute("DELETE FROM applicants")
				aligned.to_sql("applicants", connection, if_exists="append", index=False)
				connection.commit()
		except Exception as exc:
			self.logger.exception("Failed to load data into applicants table")
			raise RuntimeError(f"Failed to load data into applicants table: {exc}") from exc