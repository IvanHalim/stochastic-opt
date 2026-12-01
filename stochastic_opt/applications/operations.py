"""Inventory, uncertain project duration, and server-capacity planning."""
import numpy as np
from ..validation import array
from ..optimization import select_decision
from ..evaluation import evaluate_decision


def inventory_losses(orders, demand, purchase=4.0, sale=9.0, salvage=1.0, shortage=2.0):
    orders,demand=array(orders,'orders',1),array(demand,'demand',1)
    if np.any(orders<0) or np.any(demand<0) or not all(np.isfinite(x) and x>=0 for x in [purchase,sale,salvage,shortage]):
        raise ValueError('inventory quantities and cost parameters must be finite and nonnegative')
    q,d=orders[:,None],demand[None,:]
    return purchase*q-sale*np.minimum(q,d)-salvage*np.maximum(q-d,0)+shortage*np.maximum(d-q,0)


def inventory_critical_fractile(purchase=4.0,sale=9.0,salvage=1.0,shortage=2.0):
    if not 0<=salvage<purchase<sale+shortage:raise ValueError('need salvage < purchase < sale + shortage')
    return (sale+shortage-purchase)/(sale+shortage-salvage)


def project_completion(durations, predecessors):
    durations=array(durations,'scenario-by-task durations',2)
    n=durations.shape[1]
    if len(predecessors)!=n or np.any(durations<0):raise ValueError('task graph and nonnegative durations must agree')
    for parents in predecessors:
        if len(set(parents))!=len(parents) or any(type(j) is not int or not 0<=j<n for j in parents):
            raise ValueError('invalid predecessor indices')
    remaining=set(range(n));order=[]
    while remaining:
        ready=sorted(j for j in remaining if all(k in order for k in predecessors[j]))
        if not ready:raise ValueError('project graph contains a cycle')
        order.extend(ready);remaining.difference_update(ready)
    finish=np.zeros_like(durations)
    for j in order:
        start=finish[:,predecessors[j]].max(axis=1) if predecessors[j] else np.zeros(len(durations))
        finish[:,j]=start+durations[:,j]
    return finish.max(axis=1)


def schedule_losses(actions, durations, predecessors, deadline=18.0, late_cost=30.0):
    """Action = duration multipliers and upfront cost; no shared-resource model."""
    durations=array(durations,'durations',2)
    if not np.isfinite(deadline) or not np.isfinite(late_cost) or late_cost<0:raise ValueError('invalid scheduling costs')
    costs=[];completions=[]
    for action in actions:
        factors=array(action['multipliers'],'duration multipliers',1)
        price=float(action['cost'])
        if len(factors)!=durations.shape[1] or np.any(factors<=0) or not np.isfinite(price) or price<0:
            raise ValueError('invalid acceleration action')
        completion=project_completion(durations*factors,predecessors)
        completions.append(completion)
        costs.append(price+late_cost*np.maximum(completion-deadline,0))
    return np.array(costs),np.array(completions)


def capacity_losses(servers, load, per_server=25.0, capacity=100.0, overflow_cost=2.0):
    servers,load=array(servers,'server choices',1),array(load,'load',1)
    if np.any(servers<1) or np.any(servers!=np.floor(servers)) or np.any(load<0):raise ValueError('servers are positive integers and load nonnegative')
    if not all(np.isfinite(v) and v>=0 for v in [per_server,capacity,overflow_cost]) or capacity==0:raise ValueError('invalid capacity parameters')
    return per_server*servers[:,None]+overflow_cost*np.maximum(load[None,:]-capacity*servers[:,None],0)


def operations_experiment(kind='inventory',seed=7,train_size=300,test_size=2000,alpha=0.95):
    from ..validation import positive_int
    positive_int(train_size,'training samples',low=2,high=10000)
    positive_int(test_size,'test samples',low=2,high=100000)
    streams=np.random.SeedSequence(seed).spawn(2)
    train_rng,test_rng=[np.random.default_rng(s) for s in streams]
    if kind=='inventory':
        actions=list(range(20,181,5));train=train_rng.lognormal(np.log(80)-.5*.35**2,.35,train_size);test=test_rng.lognormal(np.log(80)-.5*.35**2,.35,test_size)
        training=inventory_losses(actions,train);held_out=inventory_losses(actions,test)
        violations_train=train[None,:]-np.array(actions)[:,None]
        violations_test=test[None,:]-np.array(actions)[:,None]
        labels=[f'Order {q}' for q in actions];event='stockout';units='cost (negative means profit)'
    elif kind=='capacity':
        actions=list(range(1,13))
        def loads(rng,n):
            base=rng.lognormal(np.log(420)-.5*.3**2,.3,n)
            return base+200*rng.binomial(1,.12,n)
        train,test=loads(train_rng,train_size),loads(test_rng,test_size)
        training=capacity_losses(actions,train);held_out=capacity_losses(actions,test)
        violations_train=train[None,:]-100*np.array(actions)[:,None]
        violations_test=test[None,:]-100*np.array(actions)[:,None]
        labels=[f'{n} servers' for n in actions];event='demand exceeds capacity';units='cost per planning interval'
    elif kind=='scheduling':
        parents=[[],[0],[0],[1,2]]
        means=np.array([4.,7.,6.,3.]);sigma=.3
        train=train_rng.lognormal(np.log(means)-.5*sigma**2,sigma,(train_size,4))
        test=test_rng.lognormal(np.log(means)-.5*sigma**2,sigma,(test_size,4))
        actions=[dict(name='Standard',multipliers=[1,1,1,1],cost=0),
                 dict(name='Accelerate middle tasks',multipliers=[1,.75,.75,1],cost=30),
                 dict(name='Accelerate all tasks',multipliers=[.75]*4,cost=65)]
        training,train_finish=schedule_losses(actions,train,parents)
        held_out,test_finish=schedule_losses(actions,test,parents)
        violations_train=train_finish-18;violations_test=test_finish-18
        labels=[a['name'] for a in actions];event='finish after deadline';units='upfront cost plus lateness cost'
    else:raise ValueError('unknown operations case')
    rows=[]
    for criterion in ['mean','cvar','worst','minimax_regret','utility','chance']:
        if criterion=='chance':
            # Constrain event probability while minimizing financial/operational cost.
            feasible=(violations_train>0).mean(axis=1)<=.1+1e-12
            if not feasible.any():
                rows.append(dict(criterion=criterion,status='infeasible',reason='no action meets the training event limit'));continue
            index=int(np.argmin(np.where(feasible,training.mean(axis=1),np.inf)))
            decision=dict(index=index,criterion=criterion,scope='best finite action with training event probability <= 10%')
        else:decision=select_decision(training,criterion,alpha=alpha,risk_aversion=.01)
        index=decision['index']
        risk=evaluate_decision(held_out[index],alpha)
        violation=evaluate_decision(violations_test[index],alpha)
        rows.append(dict(criterion=criterion,status='selected',action=labels[index],index=index,
                         decision=decision,training_mean=float(training[index].mean()),test_risk=risk,
                         event_probability=violation['probability_exceedance'],event_interval=violation['violation_interval_95']))
    return dict(kind=kind,seed=seed,train_size=train_size,test_size=test_size,alpha=alpha,
                units=units,event=event,actions=labels,rows=rows,
                action_mean_costs=held_out.mean(axis=1).tolist(),
                selected_loss_samples={row['criterion']:held_out[row['index']].tolist() for row in rows if row['status']=='selected'},
                limitations='Synthetic independent train/test scenarios. Empirical chance constraints do not certify population feasibility. Worst-case means worst supplied scenario, not all possible outcomes.')
