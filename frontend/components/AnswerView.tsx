"use client";

import React from "react";

// Minimal markdown renderer for the answer: paragraphs, headings, lists,
// blockquotes, **bold**, `code`, and — the important part — [n] citation
// markers rendered as clickable chips that highlight the source.

interface Props {
  markdown: string;
  onCite: (n: number) => void;
  activeSource: number | null;
}

const INLINE_TOKEN = /(\*\*[^*]+\*\*|`[^`]+`|\[\d+\])/g;

function renderInline(
  text: string,
  onCite: (n: number) => void,
  activeSource: number | null,
  keyPrefix: string
): React.ReactNode[] {
  return text.split(INLINE_TOKEN).map((part, i) => {
    const key = `${keyPrefix}-${i}`;
    if (/^\[\d+\]$/.test(part)) {
      const n = parseInt(part.slice(1, -1), 10);
      return (
        <button
          key={key}
          className={`cite${activeSource === n ? " cite-active" : ""}`}
          onClick={() => onCite(n)}
          title={`show source ${n}`}
        >
          {n}
        </button>
      );
    }
    if (part.startsWith("**") && part.endsWith("**")) {
      return <strong key={key}>{part.slice(2, -2)}</strong>;
    }
    if (part.startsWith("`") && part.endsWith("`")) {
      return <code key={key}>{part.slice(1, -1)}</code>;
    }
    return <React.Fragment key={key}>{part}</React.Fragment>;
  });
}

export default function AnswerView({ markdown, onCite, activeSource }: Props) {
  const blocks: React.ReactNode[] = [];
  const lines = markdown.split("\n");
  let paragraph: string[] = [];
  let list: string[] = [];
  let quote: string[] = [];

  const flush = (idx: number) => {
    if (paragraph.length) {
      blocks.push(
        <p key={`p${idx}`}>
          {renderInline(paragraph.join(" "), onCite, activeSource, `p${idx}`)}
        </p>
      );
      paragraph = [];
    }
    if (list.length) {
      blocks.push(
        <ul key={`ul${idx}`}>
          {list.map((item, j) => (
            <li key={j}>{renderInline(item, onCite, activeSource, `li${idx}-${j}`)}</li>
          ))}
        </ul>
      );
      list = [];
    }
    if (quote.length) {
      blocks.push(
        <blockquote key={`q${idx}`}>
          {renderInline(quote.join(" "), onCite, activeSource, `q${idx}`)}
        </blockquote>
      );
      quote = [];
    }
  };

  lines.forEach((line, idx) => {
    const trimmed = line.trim();
    if (!trimmed) {
      flush(idx);
    } else if (trimmed.startsWith("> ")) {
      if (paragraph.length || list.length) flush(idx);
      quote.push(trimmed.slice(2));
    } else if (/^#{1,4}\s/.test(trimmed)) {
      flush(idx);
      const level = trimmed.match(/^#+/)![0].length;
      const text = trimmed.replace(/^#+\s*/, "");
      const Tag = (`h${Math.min(level + 2, 6)}`) as keyof JSX.IntrinsicElements;
      blocks.push(
        <Tag key={`h${idx}`}>{renderInline(text, onCite, activeSource, `h${idx}`)}</Tag>
      );
    } else if (/^[-*]\s/.test(trimmed)) {
      if (paragraph.length || quote.length) flush(idx);
      list.push(trimmed.replace(/^[-*]\s+/, ""));
    } else {
      if (list.length || quote.length) flush(idx);
      paragraph.push(trimmed);
    }
  });
  flush(lines.length);

  return <div className="answer-body">{blocks}</div>;
}
