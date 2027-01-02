//! Hardened, zero-dependency XML/SVG parser with strict security sanitization.
//!
//! Security guarantees:
//! - Rejects `<!DOCTYPE`, `<!ENTITY`, and all DTD declarations (zero XXE / billion-laughs risk).
//! - Enforces hard bounds on input size, element count, attribute count, and nesting depth.
//! - Strips executable / external-fetch elements (`<script>`, `<foreignObject>`, `<image>`,
//!   `<iframe>`, `<embed>`, `<object>`, `<animate*>`, `<set>`, `<handler>`) and all `on*`
//!   event-handler attributes or non-local (`http:`, `https:`, `file:`, `javascript:`, `data:`)
//!   `href` / `xlink:href` references.

use crate::CoreError;

/// Maximum accepted SVG input byte length (2 MiB).
pub const MAX_SVG_BYTES: usize = 2 * 1024 * 1024;
/// Maximum accepted XML element count per SVG document.
pub const MAX_SVG_ELEMENTS: usize = 8_192;
/// Maximum accepted XML nesting depth per SVG document.
pub const MAX_SVG_DEPTH: usize = 64;
/// Maximum attributes per element.
const MAX_ATTRS_PER_ELEM: usize = 128;

/// Sanitized SVG XML element node.
#[derive(Debug, Clone)]
pub struct SvgNode {
    pub tag: String,
    pub attrs: Vec<(String, String)>,
    pub children: Vec<SvgNode>,
    pub text: String,
}

impl SvgNode {
    /// Look up an attribute value by exact name (case-sensitive, falling back to local name).
    pub fn attr(&self, name: &str) -> Option<&str> {
        self.attrs
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }
}

/// Sanitized SVG document root.
#[derive(Debug, Clone)]
pub struct ParsedSvg {
    pub root: SvgNode,
    pub stripped_elements: usize,
    pub stripped_attrs: usize,
}

fn is_forbidden_tag(tag_lower: &str) -> bool {
    matches!(
        tag_lower,
        "script"
            | "foreignobject"
            | "image"
            | "iframe"
            | "embed"
            | "object"
            | "handler"
            | "animate"
            | "animatemotion"
            | "animatetransform"
            | "animatecolor"
            | "set"
            | "audio"
            | "video"
            | "feimage"
    )
}

fn is_unsafe_url_value(val: &str) -> bool {
    let trimmed = val.trim();
    if trimmed.is_empty() || trimmed.starts_with('#') {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    lower.starts_with("http://")
        || lower.starts_with("https://")
        || lower.starts_with("file:")
        || lower.starts_with("javascript:")
        || lower.starts_with("data:")
        || lower.starts_with("//")
        || lower.contains("://")
}

fn is_unsafe_attr(name: &str, value: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    let local = lower.rsplit(':').next().unwrap_or(lower.as_str());
    if local.starts_with("on") && local.len() > 2 {
        return true;
    }
    if local == "href" && is_unsafe_url_value(value) {
        return true;
    }
    let val_lower = value.to_ascii_lowercase();
    val_lower.contains("javascript:")
        || val_lower.contains("url(http:")
        || val_lower.contains("url(https:")
        || val_lower.contains("url(\"http:")
        || val_lower.contains("url(\"https:")
        || val_lower.contains("url('http:")
        || val_lower.contains("url('https:")
        || val_lower.contains("url(file:")
        || val_lower.contains("url(\"file:")
        || val_lower.contains("url('file:")
        || val_lower.contains("url(data:")
        || val_lower.contains("url(\"data:")
        || val_lower.contains("url('data:")
        || val_lower.contains("url(//")
        || val_lower.contains("url(\"//")
        || val_lower.contains("url('//")
}

fn decode_xml_entities(raw: &str) -> String {
    if !raw.contains('&') {
        return raw.to_string();
    }
    let mut out = String::with_capacity(raw.len());
    let bytes = raw.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'&'
            && let Some(rel_semi) = raw[i + 1..].find(';')
        {
            let ent = &raw[i + 1..i + 1 + rel_semi];
            let decoded = match ent {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                _ if ent.starts_with("#x") || ent.starts_with("#X") => {
                    u32::from_str_radix(&ent[2..], 16)
                        .ok()
                        .and_then(char::from_u32)
                }
                _ if ent.starts_with('#') => ent[1..].parse::<u32>().ok().and_then(char::from_u32),
                _ => None,
            };
            if let Some(ch) = decoded {
                out.push(ch);
                i += rel_semi + 2;
                continue;
            }
        }
        if let Some(ch) = raw[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

struct XmlParser<'a> {
    src: &'a str,
    pos: usize,
    elem_count: usize,
    stripped_elements: usize,
    stripped_attrs: usize,
}

impl<'a> XmlParser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            pos: 0,
            elem_count: 0,
            stripped_elements: 0,
            stripped_attrs: 0,
        }
    }

    fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.src.as_bytes().get(self.pos) {
            if b.is_ascii_whitespace() {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn starts_with_ci(&self, pat: &str) -> bool {
        let r = self.rest();
        r.len() >= pat.len()
            && r.is_char_boundary(pat.len())
            && r[..pat.len()].eq_ignore_ascii_case(pat)
    }

    fn skip_misc(&mut self) -> Result<(), CoreError> {
        loop {
            self.skip_ws();
            let r = self.rest();
            if r.starts_with("<!--") {
                if let Some(end) = r.find("-->") {
                    self.pos += end + 3;
                } else {
                    return Err(CoreError::InvalidSpec(
                        "SVG parse error: unterminated XML comment".to_string(),
                    ));
                }
            } else if r.starts_with("<?") {
                if let Some(end) = r.find("?>") {
                    self.pos += end + 2;
                } else {
                    return Err(CoreError::InvalidSpec(
                        "SVG parse error: unterminated processing instruction".to_string(),
                    ));
                }
            } else if self.starts_with_ci("<!doctype")
                || self.starts_with_ci("<!entity")
                || self.starts_with_ci("<!element")
                || self.starts_with_ci("<!attlist")
                || self.starts_with_ci("<!notation")
            {
                return Err(CoreError::InvalidSpec(
                    "SVG security: DTD/DOCTYPE/ENTITY declarations are forbidden".to_string(),
                ));
            } else {
                break;
            }
        }
        Ok(())
    }

    fn parse_name(&mut self) -> Result<String, CoreError> {
        let start = self.pos;
        while let Some(ch) = self.rest().chars().next() {
            if ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | ':' | '.') {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(CoreError::InvalidSpec(
                "SVG parse error: expected XML identifier".to_string(),
            ));
        }
        Ok(self.src[start..self.pos].to_string())
    }

    fn parse_attr_value(&mut self) -> Result<String, CoreError> {
        self.skip_ws();
        let quote = match self.src.as_bytes().get(self.pos) {
            Some(&b'"') => '"',
            Some(&b'\'') => '\'',
            _ => {
                return Err(CoreError::InvalidSpec(
                    "SVG parse error: expected quoted attribute value".to_string(),
                ));
            }
        };
        self.pos += 1;
        let start = self.pos;
        if let Some(rel_end) = self.rest().find(quote) {
            let raw = &self.src[start..start + rel_end];
            self.pos += rel_end + 1;
            Ok(decode_xml_entities(raw))
        } else {
            Err(CoreError::InvalidSpec(
                "SVG parse error: unterminated attribute value".to_string(),
            ))
        }
    }

    fn skip_forbidden_subtree(&mut self, open_tag: &str, depth: usize) -> Result<(), CoreError> {
        if depth > MAX_SVG_DEPTH {
            return Err(CoreError::InvalidSpec(format!(
                "SVG security: nesting depth exceeds limit ({MAX_SVG_DEPTH})"
            )));
        }
        let close_needle = format!("</{open_tag}");
        let mut nested = 1usize;
        while self.pos < self.src.len() && nested > 0 {
            let r = self.rest();
            if let Some(lt) = r.find('<') {
                self.pos += lt;
                let r2 = self.rest();
                if r2.starts_with("<!--") {
                    let end = r2.find("-->").ok_or_else(|| {
                        CoreError::InvalidSpec(
                            "SVG parse error: unterminated comment in skipped block".to_string(),
                        )
                    })?;
                    self.pos += end + 3;
                } else if r2.starts_with("<![CDATA[") {
                    let end = r2.find("]]>").ok_or_else(|| {
                        CoreError::InvalidSpec(
                            "SVG parse error: unterminated CDATA in skipped block".to_string(),
                        )
                    })?;
                    self.pos += end + 3;
                } else if self.starts_with_ci(&close_needle) {
                    let end = r2.find('>').ok_or_else(|| {
                        CoreError::InvalidSpec(
                            "SVG parse error: unterminated closing tag".to_string(),
                        )
                    })?;
                    self.pos += end + 1;
                    nested -= 1;
                } else if r2.starts_with('<') && !r2.starts_with("</") && !r2.starts_with("<!") {
                    // Check if same tag opened again (not self-closing).
                    let end = r2.find('>').ok_or_else(|| {
                        CoreError::InvalidSpec("SVG parse error: unterminated tag".to_string())
                    })?;
                    let inner = &r2[1..end];
                    let tag_name = inner.split_whitespace().next().unwrap_or("");
                    if tag_name.eq_ignore_ascii_case(open_tag) && !inner.trim_end().ends_with('/') {
                        nested += 1;
                    }
                    self.pos += end + 1;
                } else {
                    self.pos += 1;
                }
            } else {
                return Err(CoreError::InvalidSpec(format!(
                    "SVG parse error: unclosed <{open_tag}> element"
                )));
            }
        }
        Ok(())
    }

    fn parse_element(&mut self, depth: usize) -> Result<Option<SvgNode>, CoreError> {
        if depth > MAX_SVG_DEPTH {
            return Err(CoreError::InvalidSpec(format!(
                "SVG security: nesting depth exceeds limit ({MAX_SVG_DEPTH})"
            )));
        }
        self.elem_count += 1;
        if self.elem_count > MAX_SVG_ELEMENTS {
            return Err(CoreError::InvalidSpec(format!(
                "SVG security: element count exceeds limit ({MAX_SVG_ELEMENTS})"
            )));
        }
        if !self.rest().starts_with('<') {
            return Err(CoreError::InvalidSpec(
                "SVG parse error: expected '<'".to_string(),
            ));
        }
        self.pos += 1;
        let raw_tag = self.parse_name()?;
        let local_tag = raw_tag
            .rsplit(':')
            .next()
            .unwrap_or(raw_tag.as_str())
            .to_string();
        let tag_lower = local_tag.to_ascii_lowercase();
        let forbidden = is_forbidden_tag(&tag_lower);

        let mut attrs = Vec::new();
        let mut self_closing = false;
        loop {
            self.skip_ws();
            let r = self.rest();
            if r.starts_with("/>") {
                self.pos += 2;
                self_closing = true;
                break;
            }
            if r.starts_with('>') {
                self.pos += 1;
                break;
            }
            if r.is_empty() {
                return Err(CoreError::InvalidSpec(format!(
                    "SVG parse error: unexpected EOF inside <{raw_tag}>"
                )));
            }
            if attrs.len() >= MAX_ATTRS_PER_ELEM {
                return Err(CoreError::InvalidSpec(format!(
                    "SVG security: element <{raw_tag}> exceeds attribute limit ({MAX_ATTRS_PER_ELEM})"
                )));
            }
            let attr_name = self.parse_name()?;
            self.skip_ws();
            if !self.rest().starts_with('=') {
                return Err(CoreError::InvalidSpec(format!(
                    "SVG parse error: expected '=' after attribute {attr_name:?}"
                )));
            }
            self.pos += 1;
            let attr_val = self.parse_attr_value()?;
            if is_unsafe_attr(&attr_name, &attr_val) {
                self.stripped_attrs += 1;
            } else if !forbidden {
                attrs.push((attr_name, attr_val));
            }
        }

        if forbidden {
            self.stripped_elements += 1;
            if !self_closing {
                self.skip_forbidden_subtree(&raw_tag, depth + 1)?;
            }
            return Ok(None);
        }

        let mut node = SvgNode {
            tag: local_tag,
            attrs,
            children: Vec::new(),
            text: String::new(),
        };
        if self_closing {
            return Ok(Some(node));
        }

        loop {
            let r = self.rest();
            if r.is_empty() {
                return Err(CoreError::InvalidSpec(format!(
                    "SVG parse error: unclosed <{raw_tag}> element"
                )));
            }
            if r.starts_with("</") {
                self.pos += 2;
                let close_name = self.parse_name()?;
                self.skip_ws();
                if !self.rest().starts_with('>') {
                    return Err(CoreError::InvalidSpec(format!(
                        "SVG parse error: expected '>' closing </{close_name}>"
                    )));
                }
                self.pos += 1;
                if close_name != raw_tag {
                    return Err(CoreError::InvalidSpec(format!(
                        "SVG parse error: mismatched closing tag </{close_name}> for <{raw_tag}>"
                    )));
                }
                break;
            }
            if r.starts_with("<!--")
                || r.starts_with("<?")
                || self.starts_with_ci("<!doctype")
                || self.starts_with_ci("<!entity")
            {
                self.skip_misc()?;
                continue;
            }
            if r.starts_with("<![CDATA[") {
                let end = r.find("]]>").ok_or_else(|| {
                    CoreError::InvalidSpec("SVG parse error: unterminated CDATA".to_string())
                })?;
                node.text.push_str(&r[9..end]);
                self.pos += end + 3;
                continue;
            }
            if r.starts_with('<') {
                if let Some(child) = self.parse_element(depth + 1)? {
                    node.children.push(child);
                }
                continue;
            }
            // Text content until next `<`.
            let next_lt = r.find('<').unwrap_or(r.len());
            let chunk = &r[..next_lt];
            if !chunk.trim().is_empty() {
                node.text.push_str(&decode_xml_entities(chunk));
            }
            self.pos += next_lt;
        }

        Ok(Some(node))
    }
}

/// Parse and sanitize an SVG XML string, rejecting XXE, excessive size/depth, and non-SVG roots.
pub fn parse_and_sanitize_svg(svg_xml: &str) -> Result<ParsedSvg, CoreError> {
    if svg_xml.len() > MAX_SVG_BYTES {
        return Err(CoreError::InvalidSpec(format!(
            "SVG security: input size ({} bytes) exceeds limit ({MAX_SVG_BYTES} bytes)",
            svg_xml.len()
        )));
    }
    let trimmed = svg_xml.trim_start_matches('\u{feff}');
    let mut parser = XmlParser::new(trimmed);
    parser.skip_misc()?;
    if parser.rest().is_empty() {
        return Err(CoreError::InvalidSpec("SVG input is empty".to_string()));
    }
    let root = parser.parse_element(0)?.ok_or_else(|| {
        CoreError::InvalidSpec("SVG root element was stripped as unsafe".to_string())
    })?;
    if !root.tag.eq_ignore_ascii_case("svg") {
        return Err(CoreError::InvalidSpec(format!(
            "expected <svg> root element, got <{}>",
            root.tag
        )));
    }
    Ok(ParsedSvg {
        root,
        stripped_elements: parser.stripped_elements,
        stripped_attrs: parser.stripped_attrs,
    })
}
