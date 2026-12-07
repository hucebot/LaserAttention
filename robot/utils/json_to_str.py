import json
import copy

if __name__ == "__main__":
    # read the file
    with open('prompts/prompts_pretty.json', 'r') as file:
        data = json.load(file)

    data_copy = copy.deepcopy(data)
    examples = data["prompts"]["information_retrieval"]["examples"]

    for i, functionality in enumerate(data["prompts"].keys()):
        for j, prompts in enumerate(data["prompts"][functionality].keys()):
            for k, example in enumerate(data["prompts"][functionality]["examples"]):
                print(f"\t\t{k}: {example['assistant']}")
                # replace the correspoding entry in the copy with the string of this example
                data_copy["prompts"][functionality]["examples"][k]["assistant"] = str(example["assistant"])

    #store the copy
    with open('prompts/prompts_pretty_copy.json', 'w') as file:
        json.dump(data_copy, file, indent=4)


