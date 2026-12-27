"""An offline collection with the same filtering rules as the Chroma example."""
from math import dist, hypot


class LongTermMemory:
    def __init__(self, user_id):
        self.user_id = user_id
        self.rows = {}
        self.serial = 0

    def add(self, content, vector, kind="general", importance=5):
        self.serial += 1
        self.rows[self.serial] = dict(content=content, vector=vector, type=kind,
                                      importance=importance, user_id=self.user_id)
        return self.serial

    def get_all(self):
        return [row.copy() for row in self.rows.values() if row["user_id"] == self.user_id]

    def search(self, query, n=5, kind=None, min_importance=1):
        def unit(v):
            length = hypot(*v)
            if not length:
                raise ValueError("Undefined cosine for a zero vector")
            return [x / length for x in v]

        matches = []
        for row in self.get_all():
            if kind is not None and row["type"] != kind or row["importance"] < min_importance:
                continue
            # For unit vectors u and v, cos = 1 - ||u-v||^2 / 2.
            row["relevance"] = 1 - dist(unit(query), unit(row["vector"]))**2 / 2
            matches.append(row)
        return sorted(matches, key=lambda r: -r["relevance"])[:max(0, n)]

    def format_for_prompt(self, rows):
        return "\n".join(row["content"] for row in rows)

    def update(self, key, content, vector):
        self.rows[key].update(content=content, vector=vector)

    def delete(self, key):
        del self.rows[key]


if __name__ == "__main__":
    memory = LongTermMemory("reader")
    memory.add("tea", [1, 0], "drink", 5)
    memory.add("coffee", [-1, 0], "drink", 3)
    print(memory.search([1, 0], n=2, kind="drink"))
