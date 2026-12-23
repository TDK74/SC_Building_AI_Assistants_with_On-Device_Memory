from qdrant_edge import (Distance, EdgeConfig, EdgeShard, EdgeVectorParams,
                        FieldCondition, Filter, MatchValue, Point, Query,
                        QueryRequest, RangeFloat, UpdateOperation)

from helper import *


# %%
SHARD_DIR = fresh_start("./mem_shard")

config = EdgeConfig(
                    vectors={
                            "text":EdgeVectorParams(size=768, distance=Distance.Cosine),
                            "image":EdgeVectorParams(size=512, distance=Distance.Cosine),
                              }
                   )
shard = EdgeShard.create(SHARD_DIR, config)
print("Empty shard created at", SHARD_DIR)

# %%
question = "a good place to eat or drink nearby"

question_vector = embed_query(question)

hits = shard.query(
                    QueryRequest(
                                query=Query.Nearest(question_vector, using="text"),
                                limit=3,
                                with_payload=True,
                               )
                  )
results_table(hits,
            "Closest memories",
            query=question)

# %%
notes = load_memories(
                    "./ro_shared_data/memories.json",
                    source_type="text",
                    )
memories_table(notes[:6], f"First 6 of {len(notes)} text notes")

# %%
vectors = embed_text([m["note"] for m in notes])

vector_preview(notes[0]["note"], vectors[0])

# %%
points = [
        Point(id=m["id"], vector={"text":vector}, payload=m)
        for m, vector in zip(notes, vectors)
        ]
shard.update(UpdateOperation.upsert_points(points))
shard.optimize()

print("Stored", shard.info().points_count, "memories")
point_card(points[0], shown=0)

# %%
question = "a good place to eat or drink nearby"

question_vector = embed_query(question)

hits = shard.query(
                    QueryRequest(
                                query=Query.Nearest(question_vector, using="text"),
                                limit=3,
                                with_payload=True,
                                )
                )
results_table(hits, "Closest memories", query=question)

# %%
from qdrant_edge import PayloadSchemaType

shard.update(UpdateOperation.create_field_index("category", PayloadSchemaType.Keyword))
shard.update(UpdateOperation.create_field_index("price", PayloadSchemaType.Float))

shard.optimize()
print("Indexed category and price")

# %%
cheap_food = Filter(
                    must=[
                        FieldCondition(key="category", match=MatchValue(value="food")),
                        FieldCondition(key="price", range=RangeFloat(lt=15)),
                        ]
                    )
hits_filtered = text_search(shard, question, cheap_food)

results_table(hits_filtered, "Food under $15", query=question)

# %%
store_photos(shard, "./ro_shared_data/bank")

# %%
my_description = "a red bicycle"

description_vector = embed_query_clip(my_description)

photo_hits = shard.query(
                        QueryRequest(
                                    query=Query.Nearest(description_vector, using="image"),
                                    limit=1,
                                    with_payload=True,
                                    )
                        )
show_photo_results(photo_hits,
                    "./ro_shared_data/bank",
                    my_description)

# %%
forgotten = hits[0]

shard.update(UpdateOperation.delete_points([forgotten.id]))
shard.optimize()

print(f"Forgot id {forgotten.id}: {forgotten.payload['note']}")

# %%
hits_after = text_search(shard, question, limit=3)

display(results_table(hits, "Before", query=question))
results_table(hits_after,
            "After",
            caption="the other scores are unchanged")

# %%
latency_curve()
