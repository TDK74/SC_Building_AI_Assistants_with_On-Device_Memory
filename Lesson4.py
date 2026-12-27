from helper import *
from IPython.display import Audio


# %%
memories = load_memories("./ro_shared_data/memories.json")
day_summary(memories)

# %%
day_photos(memories, "./ro_shared_data/images")

# %%
day_notes(memories)

# %%
spoken = transcribe("./ro_shared_data/audio/question.wav")
voice = transcribe_notes(memories, "./ro_shared_data/audio")

first = voice[0]
print("Transcript:", first["transcript"])
print(len(voice), "voice notes transcribed on-device")

Audio(f"./ro_shared_data/audio/{first['audio_file']}")

# %%
shard = new_shard("./day_shard", text=768, image=512)

# %%
texts = [m for m in memories if m["source_type"] in ("text", "voice")]
store_notes(shard, texts)

# %%
photos = [m for m in memories if m["source_type"] == "photo"]
store_photo_memories(shard, photos, "./ro_shared_data/images")

# %%
def recall(question):
    text_hits = text_search(shard, question, limit=10)
    photo_hits = photo_search(shard, question, limit=1)

    return {
            "Photos": photo_hits,
            "Voice Notes": [h for h in text_hits
                            if h.payload["source_type"] == "voice"][:3],
            "Text Notes": [h for h in text_hits
                           if h.payload["source_type"] == "text"][:3],
            }

# %%
my_question = "what was the ramen place downtown"

hits = recall(my_question)
memory_inbox(hits, "./ro_shared_data/images",
             min_text_score=0.6, min_photo_score=0.23)

# %%
display(Audio("./ro_shared_data/audio/question.wav"))
print("Heard:", spoken)

# %%
hits = recall(spoken)
memory_inbox(hits, "./ro_shared_data/images",
             min_text_score=0.6, min_photo_score=0.23)

# %%
from qdrant_edge import Point, UpdateOperation

my_note = "Left the spare key with the neighbor in apartment 4B"

note_vector = embed_text([my_note])[0]

my_memory = Point(
                id=900,
                vector={"text": note_vector},
                payload={"source_type": "text", "category": "home",
                         "location": "Home", "note": my_note},
                )
shard.update(UpdateOperation.upsert_points([my_memory]))

# %%
my_question = "where did I leave the spare key"

hits = recall(my_question)
memory_inbox(hits, "./ro_shared_data/images",
             min_text_score=0.6, min_photo_score=0.23)
