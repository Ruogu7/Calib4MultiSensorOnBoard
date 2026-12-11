"""Portable LaTeX-subset to Office Math (OMML) conversion for python-docx reports.

Only python-docx/lxml are needed (no Office XSLT), so reports can be produced on build
machines without Microsoft Office. Supported: letters/digits/operators, Greek letters,
_ and ^ scripts, \\frac, \\sqrt, \\sum/\\prod/\\int with limits, accents (\\hat, \\tilde,
\\bar, \\dot, \\ddot, \\vec), \\mathrm/\\operatorname/\\mathbf/\\boldsymbol/\\mathit,
\\text{...}, \\left ... \\right delimiters and common symbols. Unsupported commands raise
ValueError instead of silently producing incorrect mathematics.
"""
import re

from docx.oxml import OxmlElement
from docx.oxml.ns import qn

GREEK = {
    'alpha': 'α', 'beta': 'β', 'gamma': 'γ', 'delta': 'δ', 'epsilon': 'ϵ', 'varepsilon': 'ε',
    'zeta': 'ζ', 'eta': 'η', 'theta': 'θ', 'vartheta': 'ϑ', 'kappa': 'κ', 'lambda': 'λ',
    'mu': 'μ', 'nu': 'ν', 'xi': 'ξ', 'pi': 'π', 'rho': 'ρ', 'sigma': 'σ', 'tau': 'τ',
    'phi': 'ϕ', 'varphi': 'φ', 'chi': 'χ', 'psi': 'ψ', 'omega': 'ω',
    'Gamma': 'Γ', 'Delta': 'Δ', 'Theta': 'Θ', 'Lambda': 'Λ', 'Xi': 'Ξ', 'Pi': 'Π',
    'Sigma': 'Σ', 'Phi': 'Φ', 'Psi': 'Ψ', 'Omega': 'Ω',
}
SYMBOLS = {
    'cdot': '·', 'times': '×', 'le': '≤', 'leq': '≤', 'ge': '≥', 'geq': '≥', 'approx': '≈',
    'neq': '≠', 'ne': '≠', 'in': '∈', 'notin': '∉', 'pm': '±', 'infty': '∞', 'partial': '∂',
    'to': '→', 'rightarrow': '→', 'leftarrow': '←', 'sim': '∼', 'propto': '∝', 'equiv': '≡',
    'lVert': '‖', 'rVert': '‖', 'Vert': '‖', 'vert': '|', 'mid': '|', 'ldots': '…', 'cdots': '⋯',
    'prime': '′', 'circ': '∘', 'top': '⊤', 'forall': '∀', 'exists': '∃', 'nabla': '∇',
    'cup': '∪', 'cap': '∩', 'subset': '⊂', 'langle': '⟨', 'rangle': '⟩', 'lbrace': '{', 'rbrace': '}',
    'quad': '\u2003', 'qquad': '\u2003\u2003', ',': '\u2009', ':': '\u2005', ';': '\u2005', ' ': ' ',
    '{': '{', '}': '}', '|': '‖', '%': '%', '#': '#', '_': '_', '&': '&',
}
ACCENTS = {'hat': '\u0302', 'tilde': '\u0303', 'bar': '\u0305', 'dot': '\u0307', 'ddot': '\u0308',
           'vec': '\u20d7'}
NARY = {'sum': '∑', 'prod': '∏', 'int': '∫'}
STYLES = {'mathrm': 'p', 'operatorname': 'p', 'mathbf': 'b', 'boldsymbol': 'bi', 'mathit': 'i'}
FUNCTIONS = {'log', 'ln', 'exp', 'det', 'tr', 'max', 'min', 'arg', 'sin', 'cos', 'tan', 'sup', 'inf'}
DELIMITERS = {'(': '(', ')': ')', '[': '[', ']': ']', '|': '|', '.': '',
              '{': '{', '}': '}', 'lbrace': '{', 'rbrace': '}', 'lVert': '‖', 'rVert': '‖', 'Vert': '‖',
              'vert': '|', 'langle': '⟨', 'rangle': '⟩'}
CHARACTERS = {'-': '\u2212', '*': '\u2217', "'": '\u2032'}

_TOKEN = re.compile(r'\\text\{([^{}]*)\}|\\([A-Za-z]+|.)|(\d+(?:\.\d+)?)|(\s+)|(.)', re.S)


def _m(tag, val=None):
    element = OxmlElement('m:' + tag)
    if val is not None:
        element.set(qn('m:val'), val)
    return element


def _box(tag, content):
    element = _m(tag)
    for child in content:
        element.append(child)
    return element


def math_run(text, style=None, normal=False):
    """One OMML run. normal=True renders document text (for \\text{...})."""
    run = _m('r')
    if normal or style:
        properties = _m('rPr')
        properties.append(_m('nor') if normal else _m('sty', style))
        run.append(properties)
    word = OxmlElement('w:rPr')
    fonts = OxmlElement('w:rFonts')
    font = 'Times New Roman' if normal else 'Cambria Math'
    fonts.set(qn('w:ascii'), font)
    fonts.set(qn('w:hAnsi'), font)
    if normal:
        fonts.set(qn('w:eastAsia'), '宋体')
    word.append(fonts)
    run.append(word)
    text_node = _m('t')
    text_node.set(qn('xml:space'), 'preserve')
    text_node.text = text
    run.append(text_node)
    return run


def _apply_style(content, style):
    for element in content:
        for run in element.iter(qn('m:r')):
            properties = run.find(qn('m:rPr'))
            if properties is None:
                properties = _m('rPr')
                run.insert(0, properties)
            if properties.find(qn('m:nor')) is not None:
                continue
            for old in properties.findall(qn('m:sty')):
                properties.remove(old)
            properties.append(_m('sty', style))
    return content


def _script(base, sub, sup):
    if sub is not None and sup is not None:
        element = _m('sSubSup')
        element.append(_box('e', base))
        element.append(_box('sub', sub))
        element.append(_box('sup', sup))
    elif sub is not None:
        element = _m('sSub')
        element.append(_box('e', base))
        element.append(_box('sub', sub))
    else:
        element = _m('sSup')
        element.append(_box('e', base))
        element.append(_box('sup', sup))
    return element


def _fraction(numerator, denominator):
    element = _m('f')
    element.append(_box('num', numerator))
    element.append(_box('den', denominator))
    return element


def _radical(body, degree=None):
    element = _m('rad')
    properties = _m('radPr')
    if degree is None:
        properties.append(_m('degHide', '1'))
    element.append(properties)
    element.append(_box('deg', degree or []))
    element.append(_box('e', body))
    return element


def _accent(body, character):
    element = _m('acc')
    properties = _m('accPr')
    properties.append(_m('chr', character))
    element.append(properties)
    element.append(_box('e', body))
    return element


def _nary(character, sub, sup, body):
    element = _m('nary')
    properties = _m('naryPr')
    properties.append(_m('chr', character))
    properties.append(_m('limLoc', 'subSup' if character == '∫' else 'undOvr'))
    if sub is None:
        properties.append(_m('subHide', '1'))
    if sup is None:
        properties.append(_m('supHide', '1'))
    element.append(properties)
    element.append(_box('sub', sub or []))
    element.append(_box('sup', sup or []))
    element.append(_box('e', body))
    return element


def _delimited(left, right, content):
    element = _m('d')
    properties = _m('dPr')
    properties.append(_m('begChr', left))
    properties.append(_m('endChr', right))
    element.append(properties)
    element.append(_box('e', content))
    return element


def tokenize(latex):
    tokens = []
    for match in _TOKEN.finditer(latex):
        text, command, number, space, character = match.groups()
        if space is not None:
            continue
        if text is not None:
            tokens.append(('text', text))
        elif command is not None:
            tokens.append(('cmd', command))
        elif number is not None:
            tokens.append(('chr', number))
        else:
            tokens.append(('chr', character))
    return tokens


class _Parser:
    def __init__(self, latex):
        self.latex = latex
        self.tokens = tokenize(latex)
        self.position = 0

    def error(self, message):
        return ValueError(f'{message} in formula: {self.latex}')

    def peek(self):
        return self.tokens[self.position] if self.position < len(self.tokens) else None

    def take(self):
        token = self.peek()
        if token is None:
            raise self.error('Unexpected end')
        self.position += 1
        return token

    def expect(self, token):
        if self.take() != token:
            raise self.error(f'Expected {token[1]!r}')

    def parse(self):
        content = self.sequence()
        if self.position != len(self.tokens):
            raise self.error(f'Unexpected token {self.tokens[self.position][1]!r}')
        return content

    def sequence(self, stop=None):
        content = []
        while True:
            token = self.peek()
            if token is None or token == ('chr', '}') or token == ('cmd', 'right') or token == stop:
                return content
            if token[0] == 'cmd' and token[1] in NARY:
                content.append(self.nary())
                continue
            content.extend(self.scripts(self.atom()))

    def group(self):
        self.expect(('chr', '{'))
        content = self.sequence()
        self.expect(('chr', '}'))
        return content

    def argument(self):
        if self.peek() == ('chr', '{'):
            return self.group()
        return self.atom()

    def limits(self):
        sub = sup = None
        for _ in range(2):
            token = self.peek()
            if token == ('chr', '_') and sub is None:
                self.take()
                sub = self.argument()
            elif token == ('chr', '^') and sup is None:
                self.take()
                sup = self.argument()
            else:
                break
        return sub, sup

    def scripts(self, base):
        sub, sup = self.limits()
        if sub is None and sup is None:
            return base
        if not base:
            raise self.error('A script requires a base')
        return [_script(base, sub, sup)]

    def nary(self):
        _, name = self.take()
        sub, sup = self.limits()
        # A braced body limits the operand; otherwise the operand extends to the group end.
        body = self.group() if self.peek() == ('chr', '{') else self.sequence()
        return _nary(NARY[name], sub, sup, body)

    def delimiter(self):
        kind, value = self.take()
        if kind in ('chr', 'cmd') and value in DELIMITERS:
            return DELIMITERS[value]
        raise self.error(f'Unsupported delimiter {value!r}')

    def atom(self):
        kind, value = self.take()
        if kind == 'text':
            return [math_run(value, normal=True)]
        if kind == 'chr':
            if value == '{':
                content = self.sequence()
                self.expect(('chr', '}'))
                return content
            if value in '}_^':
                raise self.error(f'Misplaced {value!r}')
            if value in '&\\':
                raise self.error('Alignment/line breaks are not supported')
            return [math_run(CHARACTERS.get(value, value))]
        if value in GREEK:
            return [math_run(GREEK[value])]
        if value == '!':
            return []
        if value in SYMBOLS:
            return [math_run(SYMBOLS[value])]
        if value in FUNCTIONS:
            return [math_run(value, style='p')]
        if value == 'frac':
            numerator = self.argument()
            return [_fraction(numerator, self.argument())]
        if value == 'sqrt':
            degree = None
            if self.peek() == ('chr', '['):
                self.take()
                degree = self.sequence(stop=('chr', ']'))
                self.expect(('chr', ']'))
            return [_radical(self.argument(), degree)]
        if value in ACCENTS:
            return [_accent(self.argument(), ACCENTS[value])]
        if value in STYLES:
            return _apply_style(self.argument(), STYLES[value])
        if value == 'left':
            left = self.delimiter()
            content = self.sequence()
            self.expect(('cmd', 'right'))
            return [_delimited(left, self.delimiter(), content)]
        raise self.error(f'Unsupported LaTeX command \\{value}')


def omath(latex):
    """Inline Office Math element (m:oMath) for a LaTeX-subset string."""
    return _box('oMath', _Parser(latex).parse())


def omath_para(latex, justification='center'):
    """Display Office Math paragraph element (m:oMathPara)."""
    paragraph = _m('oMathPara')
    properties = _m('oMathParaPr')
    properties.append(_m('jc', justification))
    paragraph.append(properties)
    paragraph.append(omath(latex))
    return paragraph
