"""The wording-only LLM interface shared by training and evaluation rewriting."""
import json


def rewrite_instruction(task, wordings, config, client=None, model=None, fake=False):
    if fake:
        return task.rstrip('.') + ', ' + ' and '.join(x.lower() for x in wordings) + '.'
    return client.responses.create(model=model, instructions=config['system_prompt'],
        input=json.dumps({'task':task,'preferences':wordings}),store=False).output_text
