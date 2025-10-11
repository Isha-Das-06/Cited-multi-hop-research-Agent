"""Apply the schema. Usage (from backend/): python -m scripts.init_db"""

import asyncio

from app.db import apply_schema


async def main() -> None:
    await apply_schema()
    print("schema applied")


if __name__ == "__main__":
    asyncio.run(main())
