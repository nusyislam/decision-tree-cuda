-- Pandoc Lua filter for report.pdf (see report/build_pdf.sh):
--  * drop HTML source comments (they stay in report.md);
--  * code blocks -> fvextra Verbatim with line breaking, so long lines wrap;
--  * inline code may break after / _ - . , = so long paths cannot overflow;
--  * tables: small font (footnotesize for 6+ columns); wide tables get column
--    widths proportional to their content and wrap inside cells.
local function is_comment(s) return s:match("^%s*<!%-%-") ~= nil end

function RawBlock(el)
  if el.format == "html" and is_comment(el.text) then return {} end
end
function RawInline(el)
  if el.format == "html" and is_comment(el.text) then return {} end
end

function CodeBlock(el)
  return pandoc.RawBlock("latex",
    "\\begin{Verbatim}[breaklines,breakanywhere,fontsize=\\small,frame=leftline,framerule=0.4pt,rulecolor=\\color{black!25}]\n"
    .. el.text .. "\n\\end{Verbatim}")
end

local ESC = {
  ["\\"] = "\\textbackslash{}", ["{"] = "\\{", ["}"] = "\\}", ["$"] = "\\$",
  ["&"] = "\\&", ["#"] = "\\#", ["^"] = "\\^{}", ["_"] = "\\_", ["%"] = "\\%",
  ["~"] = "\\textasciitilde{}", [" "] = "\\ ",
}
local BREAK_AFTER = { ["/"] = true, ["_"] = true, ["-"] = true, ["."] = true, [","] = true, ["="] = true }

function Code(el)
  local out = {}
  for _, cp in utf8.codes(el.text) do
    local c = utf8.char(cp)
    table.insert(out, ESC[c] or c)
    if BREAK_AFTER[c] then table.insert(out, "\\allowbreak{}") end
  end
  return pandoc.RawInline("latex", "\\texttt{" .. table.concat(out) .. "}")
end

function Table(tbl)
  -- column weight = max(longest body cell (capped), longest single word anywhere) + 4;
  -- headers only count by their longest word, since they can wrap.
  local ncols = #tbl.colspecs
  local body, word = {}, {}
  for i = 1, ncols do body[i] = 0; word[i] = 0 end
  local function scan(rows, is_head)
    for _, row in ipairs(rows) do
      for i, cell in ipairs(row.cells) do
        if i <= ncols then
          local text = pandoc.utils.stringify(cell.contents)
          local n = utf8.len(text) or #text
          if not is_head and n > body[i] then body[i] = n end
          for w in text:gmatch("%S+") do
            local m = utf8.len(w) or #w
            if m > word[i] then word[i] = m end
          end
        end
      end
    end
  end
  scan(tbl.head.rows, true)
  for _, b in ipairs(tbl.bodies) do scan(b.body, false) end
  local weight, total = {}, 0
  for i = 1, ncols do
    weight[i] = math.max(math.min(body[i], 45), word[i]) + 4
    total = total + weight[i]
  end
  if total > 60 or ncols >= 6 then
    for i = 1, ncols do tbl.colspecs[i] = { tbl.colspecs[i][1], weight[i] / total } end
  end
  local size = (ncols >= 6 or total > 110) and "\\footnotesize" or "\\small"
  -- short tables (up to 25 rows) are kept on one page: reserve their height first
  local nrows = #tbl.head.rows
  for _, b in ipairs(tbl.bodies) do nrows = nrows + #b.body end
  local keep = {}
  if nrows <= 25 then
    keep = { pandoc.RawBlock("latex", string.format("\\needspace{%d\\baselineskip}", math.floor(nrows * 1.6) + 4)) }
  end
  local out = keep
  table.insert(out, pandoc.RawBlock("latex", "{" .. size))
  table.insert(out, tbl)
  table.insert(out, pandoc.RawBlock("latex", "}"))
  return out
end

-- keep headings and bold lead-in lines (a paragraph that is only bold text) with
-- what follows: start a new page if fewer than ~8 lines remain
function Para(el)
  if #el.content == 1 and el.content[1].t == "Strong" then
    return { pandoc.RawBlock("latex", "\\needspace{8\\baselineskip}"), el }
  end
end
function Header(el)
  return { pandoc.RawBlock("latex", "\\needspace{8\\baselineskip}"), el }
end

-- a heading or bold lead-in immediately followed by a short table: reserve room
-- for both, so the heading is not left at the bottom of a page without its table
function Pandoc(doc)
  local b = doc.blocks
  local function ns(blk)
    return blk and blk.t == "RawBlock" and blk.format == "latex"
      and tonumber(blk.text:match("^\\needspace{(%d+)\\baselineskip}$"))
  end
  for i = 1, #b - 2 do
    local head, tab = ns(b[i]), ns(b[i + 2])
    if head and tab then
      b[i] = pandoc.RawBlock("latex", string.format("\\needspace{%d\\baselineskip}", tab + 4))
    end
  end
  return doc
end
