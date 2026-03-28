# how to use this RAG aI teaching assistant on your data

## step1 -collect your videos

move all your video files to the video folder

## step 2 - convert to mp3

convert all video file_to_mp3

## step 3 - convert mp3 to json

convert all the mp3 file to json by running mp3_to_json

## step 4 - convert jsons file to vector

use the file preprocess_json to convert the json files to a dataframe with embeddings and save it as a joblib pickle

## step 5 - prompt generation and feeding to llm

read the joblib file and load it into the memory then create a relevant prompt as per the user query and feed it to the LLM