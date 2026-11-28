ROLE = 'positive_first_epoch_role'

def configure(model, optimizer):
    assert not optimizer.state, 'Split groups before the first SGD update'
    pos, neg = model.prompt_learner.pos_ctx, model.prompt_learner.neg_ctx
    original = [p for g in optimizer.param_groups for p in g['params']]
    assert len({id(p) for p in original}) == len(original)
    groups = [g for g in optimizer.param_groups if any(p is pos for p in g['params'])]
    assert len(groups) == 1
    group = groups[0]
    assert {id(p) for p in group['params']} == {id(pos),id(neg)}
    new = {k:v for k,v in group.items() if k != 'params'}
    group['params'] = [pos]
    group[ROLE] = 'positive_text'
    new.update(params=[neg], **{ROLE:'negative_text'})
    optimizer.add_param_group(new)
    assert {id(p) for g in optimizer.param_groups for p in g['params']} == {id(p) for p in original}
    assert len([p for g in optimizer.param_groups for p in g['params']]) == len(original)

def positive_group(optimizer):
    return next(g for g in optimizer.param_groups if g.get(ROLE)=='positive_text')

def begin_epoch(optimizer, epoch):
    group = positive_group(optimizer)
    assert '_positive_epoch_saved_lr' not in group
    if epoch == 1:
        group['_positive_epoch_saved_lr'] = group['lr']
        group['lr'] *= .1

def end_epoch(optimizer, epoch):
    group = positive_group(optimizer)
    if epoch == 1:
        group['lr'] = group.pop('_positive_epoch_saved_lr')
    else:
        assert '_positive_epoch_saved_lr' not in group
