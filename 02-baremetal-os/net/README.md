# 02-baremetal-os/net - network control for the 02 kernel

```
netcmd.asm   the /net command (NET=1 only): which card, this machine's address and the gateway,
             start and stop, and the state; knows nothing about what the network is used for
```

`/net` brings up the card and the stack from `shared/net/` and reports problems there, so a user of
the network only asks whether it is up (`netcmd_check`). Commands and options are in the 02 README.
