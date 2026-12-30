from helper import *
from qdrant_edge import EdgeShard, Point, UpdateOperation


# %%
object_shard = new_shard("./object_shard", image=512)

# %%
def add_memory(shard, memory_id, vectors, payload):
    memory = Point(
                    id=memory_id,
                    vector=vectors,
                    payload=payload,
                    )
    shard.update(UpdateOperation.upsert_points([memory]))

def teach(shard, subject, view_paths, start_id):
    image_vectors = embed_image(view_paths)

    for i, (path, vector) in enumerate(zip(view_paths, image_vectors)):
        add_memory(
                    shard,
                    memory_id=start_id + i,
                    vectors={"image": vector},
                    payload={"label": subject, "file": path},
                    )

    shard.optimize()
    shard.flush()

# %%
seed_objects(object_shard)

# %%
show_example_object()

# %%
photo_uploader("teach")
photo_uploader("test")

# %%
try:
    object_shard.close()

except Exception as e:
    print("close failed:", e)

object_shard = EdgeShard.load("./object_shard")

# %%
test_photo = object_photos("test")
top_match = recognize(object_shard, test_photo)
recognition_result(test_photo, top_match)

# %%
SUBJECT = "rubber duck"
teach_photos = object_photos("teach")
teach(object_shard, SUBJECT, teach_photos, start_id=100)
show_taught_photos(teach_photos, SUBJECT)

# %%
top_match = recognize(object_shard, test_photo)
recognition_result(test_photo, top_match)

# %%
THRESHOLD = 0.80
threshold_calibration("./ro_shared_data/objects","./ro_shared_data/images",
                    selected=THRESHOLD, current=(SUBJECT, top_match.score))

top_match = recognize(object_shard, test_photo)
is_known = top_match.score >= THRESHOLD
recognition_result(test_photo,top_match,is_known,threshold=THRESHOLD)

# %%
ASSISTANT_DIR = "./assistant_shard"
assistant_shard = new_shard(ASSISTANT_DIR, text=768, image=512)

# %%
day, notes, photos = load_day_and_history()
store_day(assistant_shard, notes, photos)

# %%
MY_NOTE = "Rubber duck for the bath, from the toy shop on Elm Street"

photo_vector = embed_image([teach_photos[0]])[0]
note_vector = embed_text([MY_NOTE])[0]

add_memory(
            assistant_shard, memory_id=5000,
            vectors={"image": photo_vector, "text": note_vector},
            payload={"label": SUBJECT,"file": teach_photos[0],"note": MY_NOTE,},
            )
save_shard(assistant_shard)

memory_receipt(assistant_shard, SUBJECT)

# %%
question = "what is my gym locker code?"

by_meaning = text_search(assistant_shard, question, limit=3)

results_table(
            by_meaning, "Meaning only",
            query=question, when=True, price=False,
            )

# %%
LATEST_TIME = max(m["timestamp"] for m in day)
HALF_LIFE = 7 * 24 * 60 * 60
FRESHNESS_WEIGHT = 0.2

ranking = freshness_ranking(LATEST_TIME, HALF_LIFE, FRESHNESS_WEIGHT)

# %%
by_freshness = recent_text_search(assistant_shard, question, ranking)

results_table(
            by_freshness, "Meaning + freshness",
            query=question, when=True, price=False,
            )

# %%
assistant_shard.close()
assistant_shard = EdgeShard.load(ASSISTANT_DIR)

questions = ["what did I get at the toy shop?",
             "show me the bakery",
             "where did I have brunch",
             "what did the bike chain cost"]
answers = []

for question in questions:
    words = recent_text_search(assistant_shard, question, ranking, limit=1)[0]
    picture = photo_search(assistant_shard, question, limit=1)[0]
    answers.append((question, words, picture))

answers_table(answers, "./ro_shared_data/images")
