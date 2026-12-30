# Inject ARM EABI button/key arguments at the actual UI entry point.
set confirm off
set pagination off
break *handle_input
continue
set $r1 = 65
continue
if prompt[0] != 65
  echo Typing failed\n
  quit 1
end
set $r1 = 8
continue
if prompt[0]
  echo Backspace failed\n
  quit 1
end
set $r0 = 1024
break sample
continue
dump binary memory build/arm9-logits.bin logits (logits + 2048)
disable 2
continue
print stats
print (char *)story
if stats.samples == 0 || stats.samples > 64 || stats.first_ms == 0 || stats.free_bytes == 0
  echo Generation failed\n
  quit 1
end
# Restart with A and latch B at the next sampling step.
set $r0 = 1
enable 2
continue
set variable stop_keys = 2
disable 2
continue
if stats.samples > 1
  echo Cancel failed\n
  quit 1
end
set $r0 = 4
continue
if story[0] || prompt[0]
  echo Reset failed\n
  quit 1
end
disconnect
