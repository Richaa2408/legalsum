$ErrorActionPreference = "Stop"
$docx = "C:\work\legalsum\reports\final_report\LegalSum_Final_Report.docx"
$pdf  = "C:\work\legalsum\reports\final_report\LegalSum_Final_Report.pdf"
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
  $doc = $word.Documents.Open($docx)
  function Find-Marker($text) {
    $r = $doc.Content
    $f = $r.Find
    $f.ClearFormatting()
    if ($f.Execute($text)) { return $r }
    throw "marker $text not found"
  }
  # Table of contents: headings 1-3
  $r = Find-Marker "[[TOC]]"; $r.Text = ""
  [void]$doc.TablesOfContents.Add($r, $true, 1, 2)
  # List of figures / tables from caption styles only (no headings, no outline levels)
  $r = Find-Marker "[[LOF]]"; $r.Text = ""
  [void]$doc.Fields.Add($r, -1, 'TOC \h \z \t "Figure Caption,1"', $false)
  $r = Find-Marker "[[LOT]]"; $r.Text = ""
  [void]$doc.Fields.Add($r, -1, 'TOC \h \z \t "Table Caption,1"', $false)
  $doc.Repaginate()
  foreach ($t in $doc.TablesOfContents) { $t.Update() }
  [void]$doc.Fields.Update()
  foreach ($t in $doc.TablesOfContents) { $t.Update() }
  $doc.Save()
  $doc.ExportAsFixedFormat($pdf, 17)   # wdExportFormatPDF
  "pages: " + $doc.ComputeStatistics(2)
  "words: " + $doc.ComputeStatistics(0)
  $doc.Close($false)
} finally { $word.Quit() }
