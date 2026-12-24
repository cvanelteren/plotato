export interface InlineSegment {
  text: string;
  code: boolean;
}

/**
 * Split a prose string containing single-backtick inline code spans into
 * plain-text and inline-code segments for XSS-safe rendering.
 */
export function splitInlineCode(input: string): InlineSegment[] {
  if (!input || !input.includes("`")) {
    return input ? [{ text: input, code: false }] : [];
  }
  const out: InlineSegment[] = [];
  const re = /`([^`]+)`/g;
  let last = 0;
  let m: RegExpExecArray | null;
  while ((m = re.exec(input)) !== null) {
    if (m.index > last) {
      out.push({ text: input.slice(last, m.index), code: false });
    }
    out.push({ text: m[1], code: true });
    last = re.lastIndex;
  }
  if (last < input.length) {
    out.push({ text: input.slice(last), code: false });
  }
  return out;
}

/** Strip inline code backticks for plain-text attributes like meta descriptions. */
export function stripInlineCode(input: string): string {
  return input ? input.replace(/`([^`]+)`/g, "$1") : "";
}
