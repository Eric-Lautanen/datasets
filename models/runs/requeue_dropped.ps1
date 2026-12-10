# Re-queue FAILED-dropped staged batches (compile-window drops).
# Maps compact staged filenames to category slugs, appends
# "slug|models/runs/<file>" lines to land_queue.txt. Excludes
# subKA..subKD (current seeders, queued on delivery after spot-check).
$map = @{
  modules='modules'; networking='networking'; pointers='pointers'
  optionresult='option_result'; packagemanagers='package_managers'
  implicitreq='implicit_requirements'; refactoring='refactoring'
  checklist='checklist'; security='security'; diagnosing='diagnosing'
  rustexamples='rust_examples'; mutability='mutability'
  shellpipes='shell_pipes'; gitundo='git_undo'; permissions='permissions'
  prioritization='prioritization'; processes='processes'
  terminal='terminal'; testing='testing'; arrays='arrays'
  shellglobs='shell_globs'; async='async'; borrowing='borrowing'
  config='config'; datastructures='data_structures'; enums='enums'
  envvars='env_vars'; controlflow='control_flow'
  errorhandling='error_handling'; generics='generics'; gitbasics='git_basics'
  structs='structs'; traits='traits'; stackheap='stack_heap'
  stepbystep='step_by_step'; strings='strings'
  typeinference='type_inference'; variables='variables'
  verification='verification'; tradeoffs='tradeoffs'; types='types'
  regex='regex'; unicode='unicode'; ambiguity='ambiguity'
  assumptions='assumptions'; constraints='constraints'
  edgecases='edge_cases'; iterators='iterators'; loops='loops'
  imports='imports'; jsondata='json_data'; linting='linting'
  maps='maps'; memory='memory'; nullsafety='null_safety'
  ownership='ownership'; casting='casting'; functions='functions'
  dependencies='dependencies'; formatting='formatting'; apology='apology'
  buildtools='build_tools'; disagreement='disagreement'; opinion='opinion'
  planning='planning'; uncertainty='uncertainty'; comparison='comparison'
  followup='follow_up'; explaining='explaining'; smalltalk='small_talk'
  bigo='big_o'; sqlbasics='sql_basics'; clarification='clarification'
  greeting='greeting'; cicd='ci_cd'; concurrency='concurrency'
  http='http'; definition='definition'; examples='examples'; thanks='thanks'
  codereview='code_review'; summarization='summarization'
  debugging='debugging'; troubleshooting='troubleshooting'
  correction='correction'; preference='preference'
  confirmation='confirmation'; refusal='refusal'
  errormessages='error_messages'; estimation='estimation'
  composition='composition'; logging='logging'
  patternmatching='pattern_matching'
}
$exclude = @('subKA-','subKB-','subKC-','subKD-')
$lines = @()
$unmapped = @()
Get-ChildItem models\runs\sub*.jsonl | Sort-Object Name | ForEach-Object {
  $name = $_.Name
  foreach ($p in $exclude) { if ($name.StartsWith($p)) { return } }
  $compact = $name -replace '^sub[A-Z]+-', '' -replace '\.jsonl$', '' -replace '[0-9]+$', ''
  if ($map.ContainsKey($compact)) {
    $lines += "$($map[$compact])|models/runs/$name"
  } else {
    $unmapped += $name
  }
}
$lines | Add-Content models\runs\land_queue.txt
"requeued: $($lines.Count)"
"unmapped: $($unmapped.Count)"
$unmapped | ForEach-Object { "UNMAPPED $_" }
