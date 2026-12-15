# Orin report: blocked at access

Status: no Orin work done. SSH to 172.17.13.100 is refused.

- No Host entry for the Orin in ~/.ssh/config.
- Keys on flash (id_ed25519, fmnet_ed25519, cadet_*) are not accepted. The server offers only publickey and password.
- Users tried with BatchMode: pragya and nesl (nesl@172.17.13.100 appears in shell history). Both give "Permission denied (publickey,password)".
- Password auth is not attempted (rules).

Needed from the user: either append a flash public key (~/.ssh/id_ed25519.pub) to the Orin account's authorized_keys, or give the correct username plus a key to use. Then the full brief can proceed.
