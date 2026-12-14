from __future__ import annotations

import logging
from enum import Enum
from typing import Generic, TypeVar

from fastapi.encoders import jsonable_encoder
from sqlalchemy import Sequence, delete, func, insert, select, text, update
from sqlalchemy.dialects.postgresql import insert as postgres_insert
from sqlalchemy.exc import IntegrityError, ProgrammingError
from sqlalchemy.orm import DeclarativeBase, Session
from sqlalchemy.orm.decl_api import DeclarativeAttributeIntercept

logger = logging.getLogger(__name__)

TableType = TypeVar("TableType", bound=DeclarativeBase)


class QueryType(str, Enum):
    """
    An enumeration representing the different types of queries that can be executed.

    Attributes:
        JSON (str): The query result will be returned as a JSON object.
        PANDAS (str): The query result will be returned as a Pandas DataFrame.
        POLAR (str): The query result will be returned as a Polars DataFrame.
    """

    JSON = "json"
    PANDAS = "pandas"
    POLAR = "polars"


class SqlAlchemyUtil(Generic[TableType]):
    """
    A utility class for performing SQL operations using SQLAlchemy V2.
    """

    def __init__(self, session: Session, table: TableType = None):
        """
        Initializes a new instance of the SqlAlchemyUtil class.

        Args:
            session (Session): The SQLAlchemy session object.
            table (TableType, optional): The SQLAlchemy declarative base object. Defaults to None.
        """
        self.session = session
        self.table = table

    def close(self):
        """
        Closes the SQLAlchemy session.
        """
        logger.debug("Closing SQL session!")
        self.session.close()

    def insert(
        self,
        data: dict | list[dict],
        return_keys: list[str] = None,
        table: TableType = None,
    ):
        """
        Inserts a single row into the database.

        Args:
            data (dict): A dictionary containing the data to be inserted.
            return_keys (List[str], optional): A list of column names to return after the insert. Defaults to None.
            table (TableType, optional): The SQLAlchemy declarative base object. Defaults to None.

        Returns:
            A list of dictionaries containing the inserted data.
        """
        table = table or self.table
        return_keys = return_keys or []
        try:
            insert_stmt = (
                insert(table)
                .values(data)
                .returning(*(getattr(table.__table__.c, key) for key in return_keys))
            )
            self.session.execute(insert_stmt)
            self.session.commit()
        except IntegrityError as ie:
            logger.exception(
                f"IntegrityError occurred while inserting: {ie.orig}, data: {data}"
            )
            self.session.rollback()
            raise ie
        except Exception as e:
            logger.exception(f"Error occurred while inserting: {e}")
            self.session.rollback()
            raise e

    def update_with_where(
        self, data: dict, where_conditions: list, table: TableType = None
    ):
        """
        Updates rows in the database based on the given conditions.

        Args:
            data (dict): A dictionary containing the data to be updated.
            where_conditions (List): A list of conditions to filter the data.
            table (TableType, optional): The SQLAlchemy declarative base object. Defaults to None.
        """
        table = table or self.table
        try:
            update_stmt = update(table).values(data).where(*where_conditions)
            self.session.execute(update_stmt)
            self.session.commit()
        except Exception as e:
            logger.exception(f"Error occurred while updating: {e}")
            self.session.rollback()
            raise e

    def update(self, data: list[dict], table: TableType = None):
        """
        Updates multiple rows in the database.

        Args:
            data (List[dict]): A list of dictionaries containing the data to be updated.
            table (TableType, optional): The SQLAlchemy declarative base object. Defaults to None.
        """
        table = table or self.table
        try:
            self.session.execute(update(table), data)
            self.session.commit()
        except Exception as e:
            logger.exception(f"Error occurred while updating: {e}")
            self.session.rollback()
            raise e

    def upsert(
        self,
        insert_json: dict,
        primary_keys: list[str] = None,
        table: TableType = None,
        return_value: bool = False,
    ):
        """
        Inserts or updates a row in the database.

        Args:
            insert_json (dict): A dictionary containing the data to be inserted or updated.
            primary_keys (List[str], optional): A list of primary key column names. Defaults to None.
            table (TableType, optional): The SQLAlchemy declarative base object. Defaults to None.
            return_value (bool, optional): Whether to return the primary key value.
        """
        table = table or self.table
        try:
            insert_statement = (
                postgres_insert(table)
                .values(**insert_json)
                .on_conflict_do_update(index_elements=primary_keys, set_=insert_json)
            )
            if return_value and primary_keys:
                if hasattr(table, "__table__"):
                    tbl_obj = table.__table__
                else:
                    tbl_obj = table
                insert_statement = insert_statement.returning(
                    *[getattr(tbl_obj.c, pk) for pk in primary_keys]
                )

            result = self.session.execute(insert_statement)

            # fetch the ID BEFORE commit
            id_value = None
            if return_value and primary_keys:
                row = result.fetchone()
                if row:
                    id_value = row[0] if len(primary_keys) == 1 else tuple(row)

            self.session.commit()

            if return_value:
                return id_value

        except Exception as e:
            logger.exception(f"Error while upserting the record {e}")
            self.session.rollback()
            raise e

    def delete(self, where_conditions: list, table: TableType = None):
        """
        Deletes rows from the database based on the given conditions.

        Args:
            where_conditions (List): A list of conditions to filter the data.
            table (TableType, optional): The SQLAlchemy declarative base object. Defaults to None.
        """
        table = table or self.table
        try:
            delete_stmt = delete(table).where(*where_conditions)
            self.session.execute(delete_stmt)
            self.session.commit()
        except Exception as e:
            logger.exception(f"Error occurred while deleting: {e}")
            self.session.rollback()
            raise e

    def _get_columns(self, columns: list, table: TableType) -> list:
        columns_updated = []
        for column in columns:
            if isinstance(column, str):
                try:
                    columns_updated.append(getattr(table, column))
                except AttributeError:
                    columns_updated.append(text(column))
            elif isinstance(column, DeclarativeAttributeIntercept):
                columns_updated.extend(list(column.__table__.columns))
            else:
                columns_updated.append(column)
        return columns_updated

    def _build_select_query(
        self,
        table: TableType,
        where_conditions: list,
        offset: int = None,
        columns: tuple[str] = None,
        order_by: list = None,
        group_by: list = None,
    ):
        """
        Builds a select query based on the given conditions.

        Args:
            table (TableType): The SQLAlchemy declarative base object.
            where_conditions (List): A list of conditions to filter the data.
            columns (Tuple[str], optional): A tuple of column names to select. Defaults to None.

        Returns:
            The built select query.
        """
        order_by = order_by or []
        group_by = group_by or []
        select_stmt = select(*table.__table__.columns)
        if columns:
            select_stmt = select_stmt.with_only_columns(
                *self._get_columns(columns, table)
            )
        return (
            select_stmt.where(*where_conditions)
            .order_by(*order_by)
            .group_by(*group_by)
            .offset(offset)
        )

    def _get_count(self, table: TableType, where_conditions: list):
        """
        Returns the count of rows in the given table.

        Args:
            table (TableType): The SQLAlchemy declarative base object.
            where_conditions (List): A list of conditions to filter the data.

        Returns:
            The count of rows in the given table.
        """
        count_query = (
            select(table)
            .with_only_columns(func.count())
            .order_by(None)
            .where(*where_conditions)
        )
        return self.session.execute(count_query).scalar()

    def select_from_table(
        self,
        where_conditions: list,
        columns: tuple[str] = None,
        select_one: bool = False,
        offset: int = None,
        limit: int = None,
        return_count: bool = False,
        return_type: QueryType = QueryType.JSON,
        order_by: list = None,
        group_by: list = None,
        table: TableType = None,
        distinct: bool = None,
    ):
        """
        Selects data from a table based on the given conditions.

        Args:
            where_conditions (List): A list of conditions to filter the data by.
            columns (Tuple[str], optional): A tuple of column names to select. Defaults to None.
            select_one (bool, optional): Whether to select only one row. Defaults to False.
            offset (int, optional): The number of rows to skip. Defaults to None.
            limit (int, optional): The maximum number of rows to return. Defaults to None.
            return_count (bool, optional): Whether to return the count of rows. Defaults to False.
            return_type (QueryType, optional): The type of query to return. Defaults to QueryType.JSON.
            table (TableType, optional): The table to select from. Defaults to None.

        Returns:
            The selected data.
        """
        table = table or self.table
        try:
            select_stmt = self._build_select_query(
                table, where_conditions, offset, columns, order_by, group_by
            )
            print(select_stmt)
            if distinct:
                select_stmt = select_stmt.distinct()
            if select_one:
                return jsonable_encoder(
                    self.session.execute(select_stmt).mappings().first()
                )
            results = self.fetch_by_query(select_stmt.limit(limit), return_type)
            if return_count:
                return self._get_count(table, where_conditions), results
            return results
        except Exception as e:
            logger.exception(f"Error occurred while fetching: {e}")
            self.session.rollback()
            raise e

    def fetch_as_polars(self, query):
        """
        Fetches data from the database using Polars library.

        Args:
            query: SQLAlchemy query object.

        Returns:
            A Polars DataFrame object containing the fetched data.

        Raises:
            ImportError: If Polars library is not installed.
            Exception: If an error occurs while fetching the data.
        """
        try:
            pl = None
            try:
                import polars as pl
            except ImportError as ie:
                logger.exception("Polars not installed, Failed to fetch using polars")
                raise ie
            query = str(query.compile(compile_kwargs={"literal_binds": True}))
            return pl.read_database(
                query,
                self.session.bind.url.render_as_string(hide_password=False).replace(
                    "postgresql+psycopg://", "postgresql://"
                ),
                engine="connectorx",
            )
        except Exception as e:
            logger.exception(f"Error occurred while fetching using polars: {e}")

    def fetch_as_pandas(self, query):
        """
        Fetches data from the database using pandas or connectorx library.

        Args:
            query (str): SQL query to execute.

        Returns:
            pandas.DataFrame: DataFrame containing the results of the query.

        Raises:
            ImportError: If neither pandas nor connectorx library is installed.
            Exception: If an error occurs while fetching data using pandas or connectorx.
        """
        try:
            try:
                import connectorx as cx

                query = str(query.compile(compile_kwargs={"literal_binds": True}))
                return cx.read_sql(
                    self.session.bind.url.render_as_string(hide_password=False).replace(
                        "postgresql+psycopg://", "postgresql://"
                    ),
                    query,
                )
            except ImportError:
                logger.exception("Connectorx not installed, Using Fall back to pandas")
            try:
                import pandas as pd

                return pd.read_sql(query, self.session.bind)
            except ImportError as ie:
                logger.exception("Pandas not installed, Failed to fetch using pandas")
                raise ie
        except Exception as e:
            logger.exception(f"Error occurred while fetching using pandas: {e}")

    def fetch_as_json(self, query):
        """
        Executes the given SQL query and returns the result as a list of dictionaries.

        Args:
            query (str): The SQL query to execute.

        Returns:
            list: A list of dictionaries representing the result of the query.

        Raises:
            Exception: If an error occurs while fetching data.
        """
        try:
            return jsonable_encoder(self.session.execute(query).mappings().all())
        except Exception as e:
            logger.exception(f"Error occurred while fetching data: {e}")
            self.session.rollback()

    def fetch_by_query(self, query, query_type: QueryType = QueryType.JSON):
        """
        Fetches data from the database using the provided query and returns the result in the specified format.

        Args:
            query (str): The SQL query to execute.
            query_type (QueryType, optional): The format in which to return the result. Defaults to QueryType.JSON.

        Returns:
            The result of the query in the specified format.
        """
        try:
            callable_func = getattr(self, f"fetch_as_{query_type.value}")
            return callable_func(query)
        except Exception as e:
            logger.exception(f"Error occurred while fetching: {e}")

    def add_column(self, engine, table_name, column):
        column_name = column.compile(dialect=engine.dialect).string.split(".")[-1]
        column_type = column.type.compile(engine.dialect)
        sql_expression = text(
            "ALTER TABLE {} ADD COLUMN {} {}".format(
                table_name, column_name, column_type
            )
        )
        self.session.execute(sql_expression)
        self.session.commit()

    def get_next_ids(self, key):
        seq_name = f"{self.table.__tablename__}_{key}_seq"
        try:
            _id = self.session.execute(Sequence(seq_name))
            return _id
        except ProgrammingError:
            logger.info(f"No existing sequence, creating new sequence {seq_name}..")
            self.session.rollback()
            self.session.execute(text(f"CREATE SEQUENCE {seq_name} START 1;"))
            self.session.commit()
            return self.session.execute(Sequence(seq_name))

    def get_max_column_value(self, column_name: str) -> int | None:
        """
        Fetches the maximum value of the specified column.

        Args:
            column_name (str): The column name to fetch the maximum value from.

        Returns:
            Optional[int]: The maximum value of the column or None if no value is found.
        """
        try:
            max_value_query = self.session.query(
                func.max(getattr(self.table, column_name))
            )
            max_value = max_value_query.scalar()

            return max_value if max_value is not None else None

        except Exception as e:
            logger.exception(f"Error fetching max value for {column_name}: {str(e)}")
            return None
