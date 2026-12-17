# 02-baremetal-os/tlog - token-log features of the 02 kernel

The ring itself is `shared/tlog/tlog.asm`. This directory is 02's side of the token log, built only
with `make os TLOG=1`:

```
tlogcmd.asm   boot options (tlog=, tlog_wrap=), ring set-up, recording each turn's tokens, and the
              /tlog, dump, wrap, nowrap and clear commands; kernel.asm only holds the hooks
tlognet.asm   /tlog send, /tlog load and /tlog host= port= (also needs NET=1): move the log to and from a
              host over UDP with shared/net/tokxfer.asm; where it goes is the log's setting, the
              network is started by /net (02-baremetal-os/net/)
```

A new log feature (a search over the history, say) goes here as its own file with one entry point
that takes the command line and returns 1 if it handled it, the way `tlognet_cfg` and `netcmd` do; add the check in `tlogcmd`, and `kernel.asm` does not change.
