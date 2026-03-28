

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import whisper
import json

model = whisper.load_model("base")

audios = os.listdir("audios")
for audio in audios:
    if("_" in audio):
        numbers = audio.split("_")[0]
        title = audio.split("_")[1][:-4]
        print(numbers, title)
        # result = model.transcribe(audio = "audios/sample.mp3", 
        result = model.transcribe(audio = f"audios/{audio}", 
                                language="hi",
                                task="translate",
                                word_timestamps=False )
        
        chunks = []
        for segment in result["segments"]:
            chunks.append({"number":numbers,"title":title,"start": segment["start"], "end": segment["end"], "text": segment["text"] })     

        chunks_with_metadata = {"chunks":chunks,"text":result["text"]}
        # with open(f"example.json", "w") as f:
        with open(f"jsons/{audio}.json", "w") as f:
            json.dump(chunks_with_metadata,f)
            