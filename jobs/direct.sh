# this file is not meant to be executed directly

. .venv/bin/activate
nohup python -m classerr batch drive -n 8bit -b 8 -i 0:2000 -j 10 > nohup_drive8.out &
