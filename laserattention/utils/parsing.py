import re
import math
import json
import numpy as np

#--------------------------------------
# JSON
#--------------------------------------
def extract_first_json(s: str) -> dict:
    """
    Finds the first JSON object in a string by matching the first '{'
    with its corresponding closing '}'.
    """
    try:
        start_index = s.index("{")
    except ValueError:
        raise ValueError("No JSON object found (missing '{')")

    count = 0
    for i, char in enumerate(s[start_index:], start=start_index):
        if char == "{":
            count += 1
        elif char == "}":
            count -= 1

        # If count hits 0, we have found the matching closing brace
        if count == 0:
            json_str = s[start_index : i + 1]
            # Clean up common LLM mistakes (escaped underscores)
            json_str = json_str.replace("\\_", "_")

            return json.loads(json_str)

    raise ValueError("No JSON object found (unbalanced braces)")


#--------------------------------------
# MATH PARSER
#--------------------------------------
# Define token types
token_types = {
    'SQRT': r'sqrt',             # Square root keyword
    'NUMBER': r'\d+(\.\d*)?', # Integer or decimal number
    'PLUS': r'\+',
    'MINUS': r'-',
    'TIMES': r'\*',
    'DIVIDE': r'/',
    'LPAREN': r'\(',
    'RPAREN': r'\)',
    'SKIP': r'[ \t]',
    'MISMATCH': r'.',
    'POWER': r'\^',
}

token_pattern = '|'.join(f"(?P<{key}>{pattern})" for key, pattern in token_types.items())


def tokenize(code):
    tokens = []
    for match in re.finditer(token_pattern, code):
        kind = match.lastgroup
        value = match.group()
        if kind == 'NUMBER':
            value = float(value) if '.' in value else int(value)
        elif kind == 'SKIP':
            continue
        elif kind == 'MISMATCH':
            raise ValueError(f"Unexpected character: {value!r}")
        tokens.append((kind, value))
    return tokens


class Parser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.current_token = None
        self.next_token()

    def next_token(self):
        self.current_token = self.tokens.pop(0) if self.tokens else None

    def eat(self, token_type):
        if self.current_token and self.current_token[0] == token_type:
            self.next_token()
        else:
            raise ValueError(f"Expected token type {token_type}, got {self.current_token}")

    def parse(self):
        return self.expr()

    def factor(self):
        token = self.current_token

        # sqrt(<expr>)
        if token[0] == 'SQRT':
            self.eat('SQRT')
            self.eat('LPAREN')
            value = self.expr()
            self.eat('RPAREN')
            return math.sqrt(value)

        if token[0] == 'NUMBER':
            self.eat('NUMBER')
            return token[1]

        elif token[0] == 'LPAREN':
            self.eat('LPAREN')
            result = self.expr()
            self.eat('RPAREN')
            return result

        elif token[0] == 'MINUS':
            self.eat('MINUS')
            return -self.factor()

        raise ValueError(f"Unexpected token: {token}")

    def term(self):
        result = self.factor()
        while self.current_token and self.current_token[0] in ('TIMES', 'DIVIDE'):
            token = self.current_token
            if token[0] == 'TIMES':
                self.eat('TIMES')
                result *= self.factor()
            elif token[0] == 'DIVIDE':
                self.eat('DIVIDE')
                result /= self.factor()
            elif token[0] == 'POWER':
                self.eat('POWER')
                result **= self.factor()

        return result

    def expr(self):
        result = self.term()
        while self.current_token and self.current_token[0] in ('PLUS', 'MINUS'):
            token = self.current_token
            if token[0] == 'PLUS':
                self.eat('PLUS')
                result += self.term()
            elif token[0] == 'MINUS':
                self.eat('MINUS')
                result -= self.term()
        return result


def get_result(expression):
    tokens = tokenize(expression)
    parser = Parser(tokens)
    return parser.parse()



def get_pos_from_llm_response(response: dict) -> dict:
    """
    Extracts position data from an LLM response dictionary.
    The response can contain either direct numeric values for 'x', 'y', 'z'
    or mathematical expressions under 'math_expression_x', etc.
    This function generalizes to handle additional dimensions.
    """

    pos = {}
    dimensions = ['x', 'y', 'z']  # You can extend this list for more dimensions
    for axis in dimensions:
        if f'math_expression_{axis}' in response:
            expression = response[f'math_expression_{axis}']
            pos[axis] = get_result(expression)
        elif f"{axis}_pos" in response:
            pos[axis] = float(response[f"{axis}_pos"])
        elif f'math_{axis}' in response:  # Check for generalized math tags
            expression = response[f'math_{axis}']
            pos[axis] = get_result(expression)
        else:
            print("Warning: No position data found for axis:", axis)
            continue  # Dimension not present in response

    return pos
